"""conda 沙箱环境管理（refine0628-p2-capability 方案 B1）。

内容寻址 + 持久复用 + 幂等：环境名 = autobots-env-<sha8(排序依赖)>（或 config 的 shared_env），
依赖未变则跳过 create 与 pip。生成器声明 generated/requirements.txt（仅 allow-list 内），
框架在此 conda 环境装好，smoke 用该环境的 python 跑。

⚠️ 定位：本环境无可用容器（非特权），这是【依赖隔离 + 工作区限制】而非安全隔离——
生成代码以当前用户跑在平台外层会话沙箱内（残余风险已与用户确认接受）。
"""

from __future__ import annotations

import hashlib
import os
import re
import subprocess
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_CFG = _REPO_ROOT / "configs" / "sandbox.yaml"

_DEFAULTS = {
    "enabled": True, "backend": "conda", "python": "3.12",
    "system_python": "/usr/bin/python3",   # 依赖含 torch 时 venv 继承它的系统 GPU torch（NGC 容器）
    "runtime_base": ["python-dotenv", "pyyaml", "langchain-openai"],
    "shared_env": None, "keep_env": True,
    "pip_index": "https://pypi.tuna.tsinghua.edu.cn/simple",
    "pip_allowlist": ["pillow", "opencv-python-headless", "numpy", "datasets",
                      "tqdm", "orjson", "jsonschema", "imageio"],
    "setup_timeout_sec": 1200, "smoke_timeout_sec": 300, "mem_limit_mb": None,
}


def load_cfg(config_path: str | Path | None = None) -> dict:
    path = Path(config_path or os.environ.get("AUTOBOTS_SANDBOX_CONFIG") or _DEFAULT_CFG)
    cfg = dict(_DEFAULTS)
    if path.exists():
        import yaml
        raw = (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).get("sandbox", {}) or {}
        cfg.update({k: v for k, v in raw.items() if v is not None or k in ("shared_env", "mem_limit_mb")})
    return cfg


def _conda_exe() -> str:
    e = os.environ.get("CONDA_EXE")
    if e and Path(e).exists():
        return e
    for anc in Path(sys.executable).resolve().parents:
        if (anc / "bin" / "conda").exists():
            return str(anc / "bin" / "conda")
        if anc.name == "envs" and (anc.parent / "bin" / "conda").exists():
            return str(anc.parent / "bin" / "conda")
    return "conda"


def _envs_dir() -> Path:
    return Path(_conda_exe()).parent.parent / "envs"


def _pkg_name(req: str) -> str:
    return re.split(r"[<>=!~\[ ]", req.strip(), 1)[0].lower()


def filter_allowlist(requirements, allowlist) -> tuple[list[str], list[str]]:
    allow = {a.lower() for a in allowlist}
    accepted, rejected = [], []
    for r in requirements:
        r = r.strip()
        if not r or r.startswith("#"):
            continue
        (accepted if _pkg_name(r) in allow else rejected).append(r)
    return accepted, rejected


def read_requirements(generated_dir: str | Path) -> list[str]:
    f = Path(generated_dir) / "requirements.txt"
    if not f.exists():
        return []
    return [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.strip().startswith("#")]


def fingerprint(requirements, cfg=None) -> tuple[list[str], str, str]:
    """返回 (完整依赖列表, sha8, env_name)。env_name 内容寻址或 shared_env。"""
    cfg = cfg or load_cfg()
    accepted, _ = filter_allowlist(requirements, cfg["pip_allowlist"])
    full = sorted(set(cfg["runtime_base"]) | set(accepted))
    h = hashlib.sha256("\n".join(full).encode()).hexdigest()[:8]
    env_name = cfg.get("shared_env") or f"autobots-env-{h}"
    return full, h, env_name


def _pkg_name(spec: str) -> str:
    """从 'torch==2.1' / 'transformers>=4' 抽包名（小写）。"""
    return re.split(r"[=<>!~ ]", spec.strip(), 1)[0].strip().lower()


def _needs_system_torch(accepted) -> bool:
    """依赖含 torch → 走 venv 继承系统 torch。因本机为 NGC 容器：PIP_CONSTRAINT 把 torch 锁成
    nv 特制构建（torch==...nvXX.YY），清华镜像无此构建，conda 环境 pip 装 torch 必失败
    （refine0702 L1 实测）。改用 venv --system-site-packages 继承系统预装的 GPU torch。"""
    return "torch" in {_pkg_name(a) for a in accepted if a.strip()}


def ensure_env(requirements, *, log_dir: str | Path | None = None,
               config_path: str | Path | None = None) -> dict:
    """幂等地准备好沙箱环境，返回 {python, env_name, created, rejected, backend}。
    默认 conda 内容寻址环境；若依赖含 torch（NGC 容器锁 nv 构建、pip 装不了），改建
    venv --system-site-packages 继承系统 GPU torch，再 pip 装其余（PIP_CONSTRAINT 置空避 nv 锁）。
    依赖未变（指纹一致）则跳过。被 allow-list 拒绝的包记在 rejected。"""
    cfg = load_cfg(config_path)
    if not cfg.get("enabled", True):
        return {"python": sys.executable, "env_name": None, "created": False,
                "rejected": [], "note": "sandbox disabled"}

    accepted, rejected = filter_allowlist(requirements, cfg["pip_allowlist"])
    full, _, env_name = fingerprint(requirements, cfg)
    use_venv = _needs_system_torch(accepted)
    env_path = _envs_dir() / env_name
    py = env_path / "bin" / "python"
    marker = env_path / ".autobots_deps"
    fp = "\n".join(full)

    if py.exists() and marker.exists() and marker.read_text(encoding="utf-8").strip() == fp:
        return {"python": str(py), "env_name": env_name, "created": False,
                "rejected": rejected, "backend": "venv" if use_venv else "conda"}

    logf = None
    if log_dir:
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        logf = open(Path(log_dir) / "env_setup.log", "a", encoding="utf-8")

    def run(cmd, timeout, env=None):
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env)
        if logf:
            logf.write(f"$ {' '.join(cmd)}\n{r.stdout}\n{r.stderr}\n")
            logf.flush()
        return r

    try:
        if use_venv:
            sys_py = cfg.get("system_python", "/usr/bin/python3")
            # 必须是【真 venv】（有 pyvenv.cfg）才继承得到系统 torch；若路径是残留 conda env/半成品
            # （如上一次 conda 装 torch 失败留下的），清掉重建，否则会往无系统 torch 的环境里装。
            if not (env_path / "pyvenv.cfg").exists():
                import shutil
                if env_path.exists():
                    shutil.rmtree(env_path, ignore_errors=True)
                r = run([sys_py, "-m", "venv", "--system-site-packages", str(env_path)],
                        cfg["setup_timeout_sec"])
                if r.returncode != 0:
                    raise RuntimeError(f"venv 创建失败: {(r.stderr or '')[-300:]}")
            # torch 从系统继承，不 pip 装；其余照装。PIP_CONSTRAINT 置空避开 nv-torch 锁殃及其它包
            deps = [d for d in full if _pkg_name(d) != "torch"]
            if deps:
                pipenv = {**os.environ, "PIP_CONSTRAINT": ""}
                r = run([str(py), "-m", "pip", "install", "-i", cfg["pip_index"],
                         "--no-cache-dir", *deps], cfg["setup_timeout_sec"], env=pipenv)
                if r.returncode != 0:
                    raise RuntimeError(f"venv pip install 失败: {(r.stderr or '')[-400:]}")
        else:
            if not py.exists():
                r = run([_conda_exe(), "create", "-y", "-n", env_name, f"python={cfg['python']}"],
                        cfg["setup_timeout_sec"])
                if r.returncode != 0:
                    raise RuntimeError(f"conda create 失败: {(r.stderr or '')[-300:]}")
            if full:
                r = run([str(py), "-m", "pip", "install", "-i", cfg["pip_index"],
                         "--no-cache-dir", *full], cfg["setup_timeout_sec"])
                if r.returncode != 0:
                    raise RuntimeError(f"pip install 失败: {(r.stderr or '')[-400:]}")
        marker.write_text(fp, encoding="utf-8")
        if log_dir:
            fr = run([str(py), "-m", "pip", "freeze"], 120)
            (Path(log_dir) / "env_lock.txt").write_text(fr.stdout, encoding="utf-8")
    finally:
        if logf:
            logf.close()

    return {"python": str(py), "env_name": env_name, "created": True,
            "rejected": rejected, "backend": "venv" if use_venv else "conda"}
