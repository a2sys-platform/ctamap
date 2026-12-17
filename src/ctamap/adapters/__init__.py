"""Adapters: what a runtime with its own graph representation supplies to the runtime-agnostic core.

An adapter turns a runtime's objects into the four inputs of ``ctamap.build.build_map``:

  1. a ``record.Layout``: the launches of one step in issue order, each with its grid, record format, warps, phase and
     role names, and where its records live in the stamp buffer;
  2. the raw stamp words of one replay;
  3. the edges (``graph.Graph``) - from the runtime's dependency graph if it has one, else ``Graph.chain`` /
     ``Graph.from_streams``;
  4. optionally the CUPTI interval of every launch in the same replay (for unstamped kernels).

``legacy`` is the adapter for the engine this tool was extracted from (its graph IR and its stored maps).
Nothing in the core imports an adapter.
"""
