"""Standalone multiscale agent built on the pinned 1.2.2 observer and planner."""
from agent import __version__ as dependency
if dependency!='1.2.2':
    raise ImportError('Requires probing-investigator==1.2.2')
from .investigator import Investigator, Live
__version__='0.1.0'
