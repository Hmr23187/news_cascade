"""接口测试：通过 HTTP 打真实跑起来的服务，守住接口契约。

服务没起时整个文件跳过而不是失败；设置 NEWS_CASCADE_BASE 可指向容器等其他
地址，同一份断言在本地和容器上各跑一遍。
"""
import io
import os

import pytest
import requests

# 默认打本机的 python wsgi.py（8000）；容器对外的口是 nginx 的 80，
# 用环境变量换地址，同一份断言在两种环境下各跑一遍。
BASE = os.environ.get('NEWS_CASCADE_BASE', 'http://127.0.0.1:8000/api/v1')


@pytest.fixture(scope='session')
def base():
    """确认服务在跑；没跑就跳过整个文件"""
    try:
        requests.get(BASE, timeout=3)
    except requests.ConnectionError:
        pytest.skip(f'服务没启动：{BASE}。先跑 `python wsgi.py`，'
                    f'或只跑不依赖服务的部分：`pytest -m skeleton`')
    return BASE


# 冒烟

@pytest.mark.smoke
def test_service_alive(base):
    resp = requests.get(base, timeout=5)
    assert resp.status_code == 200
    assert resp.json()['code'] == 200


@pytest.mark.smoke
def test_labels_available(base):
    """类别清单必须和训练用的一致 —— 编号错位会让前端整体显示错"""
    import pathlib
    real = [ln.strip() for ln in
            (pathlib.Path(__file__).resolve().parent.parent /
             'data' / 'L1_labels.txt').read_text(encoding='utf-8').splitlines()
            if ln.strip() and not ln.startswith('#')]
    data = requests.get(f'{base}/labels', timeout=5).json()
    assert data['l1'] == real


# 有效请求

@pytest.mark.api_valid
@pytest.mark.parametrize('payload', [
    {'text': '央行宣布定向降准'},
    {'text': ['标题一', '标题二']},
    {'text': '一条很短的'},
    {'text': 'x' * 200},                       # 超长文本应被截断而不是报错
    {'text': '带 emoji 的标题 🎉🔥'},
    {'text': '  前后有空格  '},
    {'text': 'a', 'top_n': 1},
    {'text': 'a', 'top_n': 10},
])
def test_classify_valid(base, payload):
    resp = requests.post(f'{base}/classify', json=payload, timeout=30)
    assert resp.status_code == 200, resp.text
    for r in resp.json()['results']:
        assert r['decision'] in ('accept', 'escalated', 'rejected')
        assert 0.0 <= r['confidence'] <= 1.0


@pytest.mark.api_valid
def test_classify_batch_limit(base):
    """批量上限内应该正常"""
    resp = requests.post(f'{base}/classify', json={'text': ['x'] * 500}, timeout=60)
    assert resp.status_code == 200
    assert len(resp.json()['results']) == 500


# 断言三条出口可达与 trace 契约；test_classify_valid 只校验 decision 枚举，
# 永远返回 accept 的实现也能通过，故本组单独覆盖。
# 占位模式硬编码 trace，验不了可达性，跳过而非通过。
# 样本来自真实模型实测，重训后失效时换标题，不放宽断言。

_DECISION_SAMPLES = {
    # 一级两个模型答案一致 → 直接采信
    'accept': [
        '央行宣布全面降准0.5个百分点，释放长期资金约1万亿元',
        '梅西梅开二度，阿根廷3比0战胜克罗地亚',
    ],
    # 一级分歧 → 往下走，由更强的模型拍板
    'escalated': [
        '城市地铁新线路今日正式开通运营',      # l1 分歧，l2 的 student 就够
        '某地推出人才新政最高补贴百万',        # 一直升到 l3 的 teacher
        '高速公路免费通行政策或将调整',
    ],
    # 三级都拿不到把握 → 拒识，转人工
    'rejected': [
        '！！@#￥%……&*（）——+',
    ],
}


@pytest.mark.api_valid
def test_三条决策出口都可达(base):
    """三条出口各至少真实出现一次。

    任一出口一条都不出现，即说明该出口在真实路径上不可达。
    """
    stats = requests.get(base, timeout=5).json().get('stats') or {}
    if stats.get('placeholder'):
        pytest.skip('服务跑在占位模式（USE_PLACEHOLDER=true）。占位结果是把三条'
                    '出口硬编出来的，验不了可达性 —— 要跑这条请用 '
                    'USE_PLACEHOLDER=false 起服务。')

    for want, texts in _DECISION_SAMPLES.items():
        resp = requests.post(f'{base}/classify', json={'text': texts}, timeout=60)
        assert resp.status_code == 200, resp.text
        results = resp.json()['results']
        got = [r['decision'] for r in results]

        assert want in got, (
            f'这一批没有一条走到 {want}。实际是 {got}。\n'
            f'如果只是样本失效了（模型重训过），换几条标题；\n'
            f'如果 {want} 一条都出不来 —— 那是这条出口不可达，真问题。')

        for r in results:
            trace = r.get('trace') or []
            # trace 只记实际走过的级：一级采信的样本不应出现第二级段落。
            if r['decision'] == 'accept':
                assert len(trace) == 1, f'accept 只该走一级：{trace}'
            elif r['decision'] == 'escalated':
                assert len(trace) >= 2, f'escalated 至少走了两级：{trace}'
                # accept 与 escalated 的差别是走了几级，不是裁决内容：
                # 升级之后才拍板，最后一段的裁决必须是 accept。
                assert trace[-1]['verdict'] == 'accept', trace[-1]
                # 前端靠 rule.trigger 回答「这条为什么升级」
                assert (r.get('rule') or {}).get('trigger'), r.get('rule')
            elif r['decision'] == 'rejected':
                # 拒识只能发生在最后一级（build_stages 里只有 l3 配了 on_fail=REJECT）
                assert trace[-1]['verdict'] == 'reject', trace[-1]


@pytest.mark.api_valid
@pytest.mark.parametrize('encoding', ['utf-8', 'gbk'])
def test_classify_from_file(base, encoding):
    """UTF-8 和 GBK 都要能识别 —— Windows 导出的文本默认是 GBK"""
    content = '央行降准\n国足世预赛出线\n'.encode(encoding)
    resp = requests.post(f'{base}/classify_from_file',
                         files={'file': ('t.txt', io.BytesIO(content))}, timeout=30)
    assert resp.status_code == 200, resp.text
    assert resp.json()['count'] == 2


# 无效请求：必须是 4xx，不能是 500

@pytest.mark.api_invalid
@pytest.mark.parametrize('payload,desc', [
    ({}, '缺 text 字段'),
    ({'text': []}, '空数组'),
    ({'text': 123}, 'text 类型错误'),
    ({'text': None}, 'text 是 null'),
    ({'text': 'x', 'top_n': 99}, 'top_n 越界'),
    ({'text': 'x', 'top_n': 'abc'}, 'top_n 不是数字'),
    ({'text': ['x'] * 501}, '超过批量上限'),
])
def test_classify_invalid(base, payload, desc):
    resp = requests.post(f'{base}/classify', json=payload, timeout=30)
    assert 400 <= resp.status_code < 500, f'{desc}：期望 4xx，实得 {resp.status_code}'
    assert resp.json().get('message'), f'{desc}：返回里没有说明'


@pytest.mark.api_invalid
def test_classify_bad_json(base):
    resp = requests.post(f'{base}/classify', data='not json',
                         headers={'Content-Type': 'application/json'}, timeout=10)
    assert 400 <= resp.status_code < 500


@pytest.mark.api_invalid
@pytest.mark.parametrize('files,desc', [
    (None, '没传文件'),
    ({'file': ('a.txt', io.BytesIO(b''))}, '空文件'),
    ({'file': ('a.dat', io.BytesIO(b'\xff\xfe\x00\x01\xff'))}, '二进制乱码'),
])
def test_file_invalid(base, files, desc):
    resp = requests.post(f'{base}/classify_from_file', files=files, timeout=30)
    assert 400 <= resp.status_code < 500, f'{desc}：期望 4xx，实得 {resp.status_code}'


@pytest.mark.api_invalid
def test_method_not_allowed(base):
    assert requests.delete(f'{base}/classify', timeout=10).status_code == 405


@pytest.mark.api_invalid
def test_unknown_route(base):
    assert requests.get(f'{base}/nope', timeout=10).status_code == 404
