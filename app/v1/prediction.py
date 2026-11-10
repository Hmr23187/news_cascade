"""prediction - API 接口实现

设计约定：蓝图只管 HTTP，扩展只管模型。
本文件只负责收 JSON、校验参数、调用级联服务、序列化结果；
换模型、加级、改阈值均无需改动本文件。
"""
from flask import Blueprint, current_app, request

api_v1_bp = Blueprint('api_v1', __name__, url_prefix='/api/v1')

# 单次请求条数上限，防止超大请求拖垮服务。
MAX_BATCH = 500


def _ext():
    """取级联服务实例"""
    return current_app.extensions['cascade']


@api_v1_bp.route('/', methods=['GET', 'POST'])
def home():
    """服务状态

    不依赖模型加载，可直接用作容器健康检查探针。
    """
    return {'code': 200, 'message': 'API v1', 'stats': _ext().stats()}


@api_v1_bp.route('/labels', methods=['GET', 'POST'])
def labels():
    """类别体系

    l1 / l2：完整类别清单，数组下标即类别编号；模型输出的是编号，前端须查此表转名字。
    hierarchy：类别树（一级类 → 二级类），仅含至少两段路径的类，比 l1 短，不能当类别清单用。
    """
    ext = _ext()
    tax = ext.taxonomy
    l1 = ext.l1_labels
    return {
        'code': 200,
        'l1': l1,
        'l2': ext.l2_labels,
        'hierarchy': {name: tax.children_of(name) for name in l1 if tax.children_of(name)},
    }


@api_v1_bp.route('/classify', methods=['POST'])
def classify():
    """主接口：文本 → 决策结果。

    请求体 {"text": "标题"} 或 {"text": ["标题1", ...]}，可选 top_n（默认 3）。
    decision: accept 直接采信 / escalated 升级后拍板 / rejected 拒识转人工。
    结果附 trace（走过的级与各级 Top-N）与 rule（阈值及升级条件）；
    返回 top_n 个候选（约 39% 样本多标签）。完整契约见 app/extensions.py。
    """
    payload = request.get_json(silent=True) or {}
    texts = payload.get('text')
    if texts is None:
        return {'code': 400, 'message': '缺少 text 字段'}, 400

    # 单条传字符串、批量传数组，两种都接受
    if isinstance(texts, str):
        texts = [texts]
    elif not isinstance(texts, list):
        return {'code': 400, 'message': 'text 字段应为字符串或字符串数组'}, 400

    if not texts:
        return {'code': 400, 'message': '没有可推理的文本'}, 400
    if len(texts) > MAX_BATCH:
        return {'code': 400,
                'message': f'一次最多 {MAX_BATCH} 条，收到 {len(texts)} 条'}, 400

    try:
        top_n = int(payload.get('top_n', 3))
    except (TypeError, ValueError):
        return {'code': 400, 'message': 'top_n 必须是整数'}, 400
    if not 1 <= top_n <= 10:
        return {'code': 400, 'message': 'top_n 应在 1~10 之间'}, 400

    results = _ext().predict([str(t) for t in texts], top_n=top_n)
    return {'code': 200, 'results': results}


@api_v1_bp.route('/classify_from_file', methods=['POST'])
def classify_from_file():
    """上传 txt 批量识别（一行一条）

    编码先按 UTF-8 解码，失败再按 GBK；两者都不行返回 400（客户端问题，不应报 500）。
    """
    file = request.files.get('file')
    if file is None:
        return {'code': 400, 'message': '没有收到文件'}, 400

    raw = file.read()
    try:
        content = raw.decode('utf-8')
    except UnicodeDecodeError:
        try:
            content = raw.decode('gbk')
        except UnicodeDecodeError:
            return {'code': 400,
                    'message': '文件编码既不是 UTF-8 也不是 GBK，请转码后重试'}, 400

    texts = [line.strip() for line in content.splitlines() if line.strip()]
    if not texts:
        return {'code': 400, 'message': '文件里没有有效文本'}, 400

    truncated = len(texts) > MAX_BATCH
    texts = texts[:MAX_BATCH]

    results = _ext().predict(texts)
    return {'code': 200, 'count': len(results),
            'truncated': truncated, 'results': results}
