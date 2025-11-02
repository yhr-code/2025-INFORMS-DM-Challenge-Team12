import os

def init_swanlab_run(enabled: bool, project: str, name: str,
                     config: dict, tags, mode):
    """
    初始化 swanlab.run；失败时返回 None。
    """
    if not enabled:
        return None
    try:
        import swanlab
        kwargs = dict(project=project, name=name, config=config)
        if tags:
            kwargs["tags"] = tags
        if mode is not None:
            kwargs["mode"] = mode
        run = swanlab.init(**kwargs)
        return run
    except ImportError:
        print("[SwanLab] 未安装 swanlab，忽略日志。")
    except Exception as e:
        print(f"[SwanLab] 初始化失败: {e}")
    return None


def safe_log(run, metrics: dict, step=None):
    """
    安全调用 run.log；过滤非数值。
    """
    if run is None or not metrics:
        return
    clean = {}
    for k, v in metrics.items():
        if isinstance(v, (int, float)):
            clean[k] = v
        else:
            try:
                clean[k] = float(v)
            except Exception:
                pass
    if not clean:
        return
    try:
        if step is not None:
            run.log(clean, step=step)
        else:
            run.log(clean)
    except Exception as e:
        print(f"[SwanLab] log 失败: {e}")


def safe_log_artifact(run, path: str, name: str = None, silent: bool = False):
    """
    安全上传文件/目录到 swanlab。根据已有方法逐一尝试。
    如果你的版本只需要 run.log_artifact(path=..., name=...) 可以删掉其他候选。
    """
    if run is None:
        return
    if not path or not os.path.exists(path):
        if not silent:
            print(f"[SwanLab] Artifact 不存在: {path}")
        return
    name = name or os.path.basename(path.rstrip("/"))
    candidates = [
        ("log_artifact", {"path": path, "name": name}),
        ("add_artifact", {"path": path, "name": name}),
        ("upload_file", {"path": path, "name": name}),
        ("log_file", {"path": path, "name": name}),
        ("save_artifact", {"path": path, "name": name}),
        ("log_model", {"model_path": path, "name": name}),  # 若是模型
    ]
    for method, kwargs in candidates:
        if hasattr(run, method):
            try:
                getattr(run, method)(**kwargs)
                if not silent:
                    print(f"[SwanLab] Artifact 用 run.{method} 上传: {name}")
                return
            except Exception as e:
                if not silent:
                    print(f"[SwanLab] run.{method} 失败: {e}")
    # if not silent:
    #     print(f"[SwanLab] 未找到可用 artifact 方法，跳过: {path}")
