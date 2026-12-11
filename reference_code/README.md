# Original implementation

`line_interpolation/C2_interpolation_spline_v3_good_job_version_v2_old.py` is
the original implementation of the method by the first author. It contains
Yuksel's C² interpolating spline with Bézier, circular, elliptical and hybrid
interpolation functions and the time-law of the paper for open and closed
curves.

The file is kept unchanged because it is the reference for the comparisons:
`paper_experiments/verify.py` and the tests in `c2timelaw/tests/` check that
the closed-form evaluator and the toolbox reproduce its trajectories.

For new work, use the toolbox in `c2timelaw/`.
