# Oracle watch time for a tIoU guarantee on synthetic videos

A standard-library toy that computes the exact least footage needed to hold a matching clip with probability 0.8, across tIoU thresholds and three synthetic shapes of location uncertainty.

Inspired by Asgarov et al., CAPTURE: Minimizing Watch Time for Reliable Temporal Video Grounding (arXiv:2611.38466). This is a small toy illustration on synthetic data. It is not a reproduction of the paper,
it does not use the paper's data, and it says nothing about the paper's own results.

Project page: https://aarushkandukoori.github.io/oracle-watch-time-sweep-8466/

## Run it

    pip install numpy matplotlib
    python3 src/run_demo.py

It generates its own synthetic data with fixed seeds, runs in under a minute, prints a summary and writes
`results/results.json` and `results/figure.png`. Two runs give identical numbers.

## What it showed (synthetic data, one toy setup)

| result | value |
|---|---|
| Target success probability | 0.8 |
| Video length (one-second cells) | 40 |
| One likely location, tau 0.5 (watch fraction) | 0.125 |
| One likely location, tau 1.0 (watch fraction) | 0.3 |
| Two likely locations, tau 0.5 (watch fraction) | 0.25 |
| Two likely locations, tau 1.0 (watch fraction) | 0.575 |
| Two locations, tau 0.5, one piece (watch fraction) | 0.575 |
| Spread out location, tau 0.5 (watch fraction) | 0.375 |
| Spread out location, tau 1.0 (watch fraction) | 0.575 |
| Largest gap, DP vs direct success probability | 3.33e-16 |
| Lowest sampled success (random draws) | 0.7991 |
| Tool used to draw the figure | stdlib |

- In this toy run with one likely location, the shortest watched region grew from 0.125 of the video at tau 0.50 to 0.300 at tau 1.00, and allowing several pieces gave the same answer as one continuous piece.
- With two likely locations, allowing separate pieces needed 0.250 of the video at tau 0.50, while one continuous piece needed 0.575. The chosen pieces were cells (7, 12) and (27, 32).
- With a spread out location, the watch fraction rose from 0.375 at tau 0.50 to 0.575 at tau 1.00, and one piece matched any number of pieces at every tau.
- Both checks agreed with the computed regions. The largest gap between the dynamic program and the direct success probability was 3.33e-16, and the lowest sampled success was 0.7991 over 20000 draws, slightly below the 0.80 target.

## Limits

- This is a toy illustration on synthetic videos of 40 one-second cells that the code generates. It does not use the paper's data or any real video.
- There is no grounding model and no calibration step. The true moment's distribution is known exactly, so this is not a test of the paper's method.
- Only three hand-made distribution shapes and one fixed seed were tried, so the numbers describe this small setup only.

## Proposal

A one-page proposal for a small follow-up project is in `docs/proposal.pdf`.

## License

MIT. Made by Aarush Kandukoori, Carnegie Mellon University. Contact: akanduko@andrew.cmu.edu
