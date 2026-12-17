"""Record and replay uni-agent model-boundary trajectories without an LLM.

Two layers:

* Pure recording machinery (``canonical``, ``models``, ``protocols``,
  ``matcher``, ``store``, ``server``) that does not import uni-agent at all.
* A thin integration layer (``runner``, ``smoke``) that drives real uni-agent
  ``Task`` objects with their model endpoint pointed at the boundary server.
"""

__version__ = "0.1.0"
