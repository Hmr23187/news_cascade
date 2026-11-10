"""Flask 应用工厂与生命周期管理。

启动阶段不加载模型，保证服务秒起、健康检查立即通过；生产环境使用
代码兜底 SECRET_KEY 时拒绝启动，占位模式开启时打横幅放行。
"""
import os

from flask import Flask, jsonify
from werkzeug.exceptions import HTTPException

from app.config import config_map
from app.extensions import cascade_extension
from app.placeholder import plan as placeholder_plan
from app.v1.prediction import api_v1_bp


def create_app() -> Flask:
    """创建 Flask 应用：加载配置、装配扩展、注册蓝图与异常处理。"""
    app = Flask(__name__)

    env = os.getenv('FLASK_ENV', 'development')
    app.config.from_object(config_map[env]())

    _assert_production_ready(app, env)

    # 只注册配置，不加载模型；占位逻辑由工厂注入，避免扩展层反向依赖 app。
    cascade_extension.init_app(app, placeholder=placeholder_plan)

    app.register_blueprint(api_v1_bp)

    register_handlers(app)

    return app


def _assert_production_ready(app: Flask, env: str):
    """生产环境启动前检查。

    SECRET_KEY 使用代码兜底值时拒绝启动：任何人都能据此伪造签名，
    且服务运行期间没有任何异常表现。
    USE_PLACEHOLDER 为 true 时打横幅但允许启动：占位数据在响应中可识别，
    且模型接入前需要它跑通前后端联调与部署验证。
    """
    if env != 'production':
        return

    if app.config['SECRET_KEY'].startswith('fallback-'):
        raise RuntimeError(
            '生产环境必须通过环境变量 SECRET_KEY 提供密钥，'
            '不能使用代码里的兜底值。\n'
            '  生成：openssl rand -hex 32\n'
            '  配置：写进 .env（见 .env.example，该文件已在 .gitignore 中）'
        )

    if app.config.get('USE_PLACEHOLDER'):
        banner = '!' * 72
        print(f'\n{banner}')
        print('!! 警告：USE_PLACEHOLDER = true')
        print('!! /api/v1/classify 会返回**占位数据**，不是模型预测结果。')
        print('!! 接口里每条响应都带 source="placeholder"，可用于识别。')
        print('!! 模型接入后，把 .env 里的 USE_PLACEHOLDER 改成 false。')
        print(f'{banner}\n')


def register_handlers(app: Flask):
    """注册 CORS 与全局异常处理钩子。"""

    @app.after_request
    def add_cors_headers(response):
        # 开发期前端在 Vite dev server 的另一端口，需要跨域；
        # 生产环境由 Nginx 同源转发，这些头无副作用。
        response.headers['Access-Control-Allow-Origin'] = '*'
        response.headers['Access-Control-Allow-Headers'] = 'Content-Type, Authorization'
        response.headers['Access-Control-Allow-Methods'] = 'GET, POST, PUT, DELETE, OPTIONS'
        return response

    @app.errorhandler(Exception)
    def handle_exception(e):
        if isinstance(e, HTTPException):
            return jsonify({'code': e.code, 'message': e.description}), e.code

        # 栈信息只写日志，不返回给客户端
        app.logger.exception('unhandled exception!!!')
        return jsonify({'code': 500, 'message': '服务器维护中请稍后尝试'}), 500
