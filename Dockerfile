# 使用 Python 3.12.9 的精简版作为基础镜像
# 说明：去掉了编译工具、文档等非必要组件，体积更小，更适合生产环境
FROM python:3.12.9-slim

# 配置环境变量
# PYTHONDONTWRITEBYTECODE - 不生成字节码文件
# PYTHONUNBUFFERED - 禁用输出缓存
# PIP_NO_CACHE_DIR - 不缓存安装包
# PIP_DISABLE_PIP_VERSION_CHECK - 不检查版本更新
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FLASK_ENV=production

# 创建用户组和非超级管理员用户
RUN groupadd --system appuser && useradd --system --gid appuser --no-create-home appuser

# 设置工作目录
WORKDIR /app

# 复制依赖项清单文件
# 说明：依赖项清单应该带有版本号（版本锁定）
COPY --chown=appuser:appuser requirements.txt ./

# 设置下载源并安装依赖项（该参数可以在运行时替换）
ARG PIP_INDEX_URL=https://mirrors.cloud.tencent.com/pypi/simple/

RUN pip install --index-url "$PIP_INDEX_URL" -r requirements.txt

RUN pip install --index-url "$PIP_INDEX_URL" gunicorn==26.0.0

# 复制代码文件夹和入口程序
COPY --chown=appuser:appuser wsgi.py ./
COPY --chown=appuser:appuser common/ ./common/
COPY --chown=appuser:appuser infer/ ./infer/
COPY --chown=appuser:appuser app/ ./app/

# ★ 类别清单和层级树必须打进镜像。
#   服务启动后要读 data/hierarchy.txt（判层级一致性）和 data/L1_labels.txt
#   （标签编号 → 名字），缺了的话 /labels 和 /classify 会直接 500。
#   这三个文件只有几十 KB，而且必须和模型版本匹配（编号错位会导致预测张冠李戴），
#   所以跟着镜像走，不做外部挂载。
COPY --chown=appuser:appuser data/L1_labels.txt data/L2_labels.txt data/hierarchy.txt ./data/

# 创建保存模型文件的目录
RUN mkdir -p /app/model && chown appuser:appuser /app/model

# 声明端口
EXPOSE 8000

# 切换成普通用户运行后续操作（业界公认的最佳实践）
USER appuser

# 健康检查
HEALTHCHECK CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/v1/', timeout=3).status==200 else 1)"

# 启动命令
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:8000", "-t", "120", "--preload", "--access-logfile", "-", "--error-logfile", "-", "wsgi:app"]
