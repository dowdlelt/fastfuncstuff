"""Synthetic transforms of real images, for scoring registration against a known truth.

Real anatomy, synthetic geometry: ``parents`` loads the images, ``transforms`` and
``geometry`` define the moves, ``acquire`` samples and degrades the pair, ``score``
judges an answer against the move, ``adapters`` runs ffs tools in-process and
``suites`` ties them into cases. The CLI is ``ffs_synthbench``.
"""
