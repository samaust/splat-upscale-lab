"""Import-only stand-in for Pointcept's compiled `pointgroup_ops` library.

Pointcept imports it for models that AnchorSplat never runs. Using anything from it is an error.
"""


def __getattr__(name):
    if name.startswith("__"):
        raise AttributeError(name)
    if name in ("ballquery_batch_p", "bfs_cluster"):  # imported by name at load time
        return _unavailable
    raise RuntimeError(f"pointgroup_ops.{name} is not installed: AnchorSplat should not need it")


def _unavailable(*args, **kwargs):
    raise RuntimeError("pointgroup_ops is not installed: AnchorSplat should not need it")
