"""启动只读实验分析页面，无需 GPU 或 SAM API。

用法：conda activate VCAR
      python seg_analysis_viewer.py --result-dir /path/to/object-arbitrary-time
默认分析端口 8081、空间端口 8082，远程访问时需转发这两个端口。
主 Viser 的 Analyze result 按钮也会按需启动此服务。
"""

import argparse
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--result-dir', type=Path, required=True)
    parser.add_argument('--host', default='0.0.0.0')
    parser.add_argument('--port', type=int, default=8081)
    parser.add_argument('--spatial-port', type=int, default=8082)
    args = parser.parse_args()
    directory = args.result_dir.expanduser().resolve()
    if not directory.is_dir():
        parser.error('实验目录不存在')
    from seg_utils.analysis_viewer import start_analysis_server
    server = start_analysis_server(directory.parent, args.host, args.port, directory, spatial_port=args.spatial_port)
    print(f'VCAR 分析页面：http://{args.host}:{server.port}', flush=True)
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        server.close()


if __name__ == '__main__':
    main()
