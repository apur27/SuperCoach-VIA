"""Season Lab: team ratings, season Monte Carlo, player form and matchup edges.

Every heavy calculation runs on CUDA through CuPy when a GPU is present, and on NumPy
otherwise (see :mod:`supercoach_via.seasonlab.backend`). Nothing here changes the
existing analytics; this package only adds new outputs.
"""
