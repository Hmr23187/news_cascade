"""wsgi - Web 项目启动入口"""
from app import create_app

app = create_app()


if __name__ == '__main__':
    # 仅用于本地测试；生产环境用 gunicorn / waitress，并由 Nginx 反向代理。
    # 启动示例：gunicorn -w 4 -b 0.0.0.0:8000 --preload wsgi:app（模型加载慢可加 -t）
    app.run(host='127.0.0.1', port=8000)
