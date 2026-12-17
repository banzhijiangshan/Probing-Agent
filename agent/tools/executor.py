from ..verifier.completeness import Incomplete

def execute(call,*args):
    try:
        return call(*args)
    except TimeoutError:
        return dict(status="timeout")
    except Incomplete as exc:
        return dict(status="stale" if "stale" in str(exc) else "partial",detail=str(exc))
    except (OSError,RuntimeError,KeyError,TypeError,ValueError,IndexError) as exc:
        return dict(status="unavailable",detail=type(exc).__name__)
