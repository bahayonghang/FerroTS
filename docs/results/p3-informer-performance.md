# P3 CUDA performance evidence

The formal suite is `runs/p3-acceptance/20261201-current-source-linux-cuda-attempt-003` and the verified runtime source SHA256 is `8a39414aa10f879daa0dd692590a26fd17460b6f362c170965a465ae04a06a47`.

Linux CUDA ran on two NVIDIA RTX 4090 GPUs with driver 595.71.05. The Rust CLI used CUDA runtime 12.9 and Rust 1.98.0. The official runner used PyTorch 2.14.0+cu130 and Python 3.12.12. GPU0 and GPU1 refer to the physical assignments in the run receipts.

The table covers all 105 formal runs. Steady throughput excludes the first optimizer group of each epoch and divides the total steady windows by the total steady time. Recorded stage boundaries synchronize CUDA. Resumed Rust timing rows include verified committed epochs from the parent runs.

Device memory is whole-device usage sampled by nvidia-smi every 50 ms. For resumed Rust runs, memory samples describe the successful continuation command. The official PyTorch runner records allocator peaks. Rust allocator peaks and process-level memory are unavailable.

| Engine | Dataset | H | Seed | Device | Epochs | Train s | Validation s | Checkpoint s | Steady windows/s | Baseline MiB | Device peak MiB | Samples | Estimated dropped | Torch allocated peak bytes | Torch reserved peak bytes |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| official | ETTh1 | 192 | 2021 | cuda:1 | 4 | 19.052 | 2.535 | 0.104 | 1782.331 | 513.0 | 2108.0 | 580 | 0 | 996898816 | 1172307968 |
| official | ETTh1 | 192 | 2022 | cuda:0 | 4 | 17.283 | 2.133 | 0.036 | 1970.505 | 18.0 | 1613.0 | 526 | 0 | 996898816 | 1172307968 |
| official | ETTh1 | 192 | 2023 | cuda:0 | 4 | 17.414 | 2.163 | 0.035 | 1953.526 | 18.0 | 1613.0 | 529 | 0 | 996898816 | 1172307968 |
| official | ETTh1 | 336 | 2021 | cuda:1 | 4 | 24.716 | 3.970 | 0.114 | 1345.624 | 535.0 | 2714.0 | 763 | 0 | 1259835392 | 1784676352 |
| official | ETTh1 | 336 | 2022 | cuda:0 | 4 | 22.350 | 3.030 | 0.033 | 1488.997 | 18.0 | 2197.0 | 666 | 0 | 1259835392 | 1784676352 |
| official | ETTh1 | 336 | 2023 | cuda:0 | 4 | 22.544 | 3.354 | 0.045 | 1477.570 | 18.0 | 2197.0 | 688 | 0 | 1259835392 | 1784676352 |
| official | ETTh1 | 720 | 2021 | cuda:1 | 7 | 66.283 | 9.611 | 0.471 | 830.194 | 513.0 | 3112.0 | 1824 | 0 | 1969114112 | 2225078272 |
| official | ETTh1 | 720 | 2022 | cuda:0 | 5 | 43.421 | 5.958 | 0.093 | 907.178 | 18.0 | 2617.0 | 1214 | 0 | 1969114112 | 2225078272 |
| official | ETTh1 | 720 | 2023 | cuda:0 | 7 | 60.188 | 8.011 | 0.180 | 914.845 | 18.0 | 2617.0 | 1632 | 0 | 1969114112 | 2225078272 |
| official | ETTh1 | 96 | 2021 | cuda:0 | 4 | 13.492 | 1.691 | 0.029 | 2564.934 | 18.0 | 1365.0 | 430 | 0 | 733044736 | 912261120 |
| official | ETTh1 | 96 | 2022 | cuda:0 | 4 | 13.421 | 1.687 | 0.029 | 2576.677 | 18.0 | 1365.0 | 424 | 0 | 733044736 | 912261120 |
| official | ETTh1 | 96 | 2023 | cuda:0 | 4 | 13.491 | 1.696 | 0.029 | 2563.244 | 18.0 | 1365.0 | 424 | 0 | 733044736 | 912261120 |
| official | ETTh2 | 192 | 2021 | cuda:0 | 4 | 17.162 | 2.121 | 0.029 | 1982.213 | 18.0 | 1613.0 | 517 | 0 | 996898816 | 1172307968 |
| official | ETTh2 | 192 | 2022 | cuda:0 | 4 | 16.943 | 2.130 | 0.030 | 2008.449 | 18.0 | 1613.0 | 515 | 0 | 996898816 | 1172307968 |
| official | ETTh2 | 192 | 2023 | cuda:1 | 4 | 19.763 | 2.987 | 0.105 | 1717.336 | 533.0 | 2128.0 | 615 | 0 | 996898816 | 1172307968 |
| official | ETTh2 | 336 | 2021 | cuda:0 | 5 | 28.456 | 3.997 | 0.083 | 1457.805 | 18.0 | 2197.0 | 826 | 0 | 1259835392 | 1784676352 |
| official | ETTh2 | 336 | 2022 | cuda:1 | 4 | 25.658 | 4.098 | 0.107 | 1294.808 | 513.0 | 2692.0 | 792 | 0 | 1259835392 | 1784676352 |
| official | ETTh2 | 336 | 2023 | cuda:0 | 8 | 44.744 | 5.962 | 0.235 | 1477.753 | 18.0 | 2197.0 | 1232 | 0 | 1259835392 | 1784676352 |
| official | ETTh2 | 720 | 2021 | cuda:1 | 6 | 56.605 | 8.308 | 0.225 | 833.930 | 513.0 | 3112.0 | 1580 | 0 | 1969114112 | 2225078272 |
| official | ETTh2 | 720 | 2022 | cuda:0 | 4 | 34.859 | 4.945 | 0.037 | 905.424 | 18.0 | 2617.0 | 998 | 0 | 1969114112 | 2225078272 |
| official | ETTh2 | 720 | 2023 | cuda:0 | 4 | 34.246 | 4.453 | 0.032 | 921.876 | 18.0 | 2617.0 | 970 | 0 | 1969114112 | 2225078272 |
| official | ETTh2 | 96 | 2021 | cuda:1 | 4 | 15.250 | 2.015 | 0.103 | 2261.389 | 513.0 | 1860.0 | 483 | 0 | 733044736 | 912261120 |
| official | ETTh2 | 96 | 2022 | cuda:0 | 4 | 13.461 | 1.692 | 0.030 | 2569.375 | 18.0 | 1365.0 | 422 | 0 | 733044736 | 912261120 |
| official | ETTh2 | 96 | 2023 | cuda:1 | 5 | 19.210 | 2.573 | 0.244 | 2236.964 | 513.0 | 1860.0 | 583 | 0 | 733044736 | 912261120 |
| official | ETTm1 | 192 | 2021 | cuda:0 | 4 | 69.980 | 9.622 | 0.031 | 1967.775 | 18.0 | 1613.0 | 1925 | 0 | 996898816 | 1172307968 |
| official | ETTm1 | 192 | 2022 | cuda:1 | 4 | 82.157 | 13.384 | 0.104 | 1675.170 | 513.0 | 2108.0 | 2345 | 0 | 996898816 | 1172307968 |
| official | ETTm1 | 192 | 2023 | cuda:0 | 4 | 69.676 | 9.340 | 0.030 | 1976.081 | 18.0 | 1613.0 | 1902 | 0 | 996898816 | 1172307968 |
| official | ETTm1 | 336 | 2021 | cuda:0 | 4 | 92.800 | 13.913 | 0.031 | 1476.216 | 18.0 | 2197.0 | 2566 | 0 | 1259835392 | 1784676352 |
| official | ETTm1 | 336 | 2022 | cuda:1 | 4 | 105.205 | 19.478 | 0.110 | 1301.473 | 533.0 | 2712.0 | 3083 | 0 | 1259835392 | 1784676352 |
| official | ETTm1 | 336 | 2023 | cuda:0 | 4 | 94.104 | 15.376 | 0.036 | 1455.395 | 18.0 | 2197.0 | 2682 | 0 | 1259835392 | 1784676352 |
| official | ETTm1 | 720 | 2021 | cuda:1 | 4 | 161.228 | 27.211 | 0.102 | 838.776 | 513.0 | 3112.0 | 4572 | 2 | 1969114112 | 2225078272 |
| official | ETTm1 | 720 | 2022 | cuda:1 | 5 | 203.317 | 35.067 | 0.233 | 831.093 | 513.0 | 3112.0 | 5714 | 0 | 1969114112 | 2225078272 |
| official | ETTm1 | 720 | 2023 | cuda:0 | 5 | 186.003 | 29.721 | 0.090 | 908.586 | 18.0 | 2618.0 | 5160 | 0 | 1969114112 | 2225078272 |
| official | ETTm1 | 96 | 2021 | cuda:0 | 4 | 53.410 | 6.853 | 0.030 | 2589.033 | 18.0 | 1365.0 | 1473 | 0 | 733044736 | 912261120 |
| official | ETTm1 | 96 | 2022 | cuda:1 | 5 | 76.977 | 10.630 | 0.220 | 2241.593 | 513.0 | 1860.0 | 2108 | 0 | 733044736 | 912261120 |
| official | ETTm1 | 96 | 2023 | cuda:0 | 5 | 67.460 | 8.578 | 0.076 | 2559.099 | 18.0 | 1365.0 | 1819 | 0 | 733044736 | 912261120 |
| official | ETTm2 | 192 | 2021 | cuda:1 | 4 | 82.994 | 12.459 | 0.108 | 1658.192 | 513.0 | 2128.0 | 2335 | 0 | 996898816 | 1172307968 |
| official | ETTm2 | 192 | 2022 | cuda:0 | 4 | 70.221 | 9.583 | 0.030 | 1960.748 | 18.0 | 1614.0 | 1914 | 0 | 996898816 | 1172307968 |
| official | ETTm2 | 192 | 2023 | cuda:0 | 4 | 69.683 | 10.426 | 0.030 | 1976.226 | 18.0 | 1614.0 | 1943 | 0 | 996898816 | 1172307968 |
| official | ETTm2 | 336 | 2021 | cuda:1 | 4 | 101.291 | 18.192 | 0.106 | 1354.475 | 18.0 | 2197.0 | 3052 | 1 | 1259835392 | 1784676352 |
| official | ETTm2 | 336 | 2022 | cuda:0 | 4 | 92.619 | 12.570 | 0.028 | 1478.616 | 186.0 | 2365.0 | 2568 | 0 | 1259835392 | 1784676352 |
| official | ETTm2 | 336 | 2023 | cuda:0 | 4 | 92.223 | 13.270 | 0.028 | 1484.958 | 186.0 | 2365.0 | 2588 | 0 | 1259835392 | 1784676352 |
| official | ETTm2 | 720 | 2021 | cuda:1 | 4 | 161.838 | 27.693 | 0.101 | 835.564 | 18.0 | 2617.0 | 4646 | 0 | 1969114112 | 2225078272 |
| official | ETTm2 | 720 | 2022 | cuda:0 | 5 | 186.196 | 30.958 | 0.090 | 907.603 | 186.0 | 2785.0 | 5255 | 0 | 1969114112 | 2225078272 |
| official | ETTm2 | 720 | 2023 | cuda:0 | 4 | 150.126 | 23.359 | 0.039 | 900.845 | 186.0 | 2785.0 | 4206 | 0 | 1969114112 | 2225078272 |
| official | ETTm2 | 96 | 2021 | cuda:1 | 4 | 61.371 | 8.283 | 0.102 | 2251.336 | 538.0 | 1885.0 | 1702 | 0 | 733044736 | 912261120 |
| official | ETTm2 | 96 | 2022 | cuda:0 | 4 | 53.685 | 6.858 | 0.030 | 2576.007 | 18.0 | 1366.0 | 1480 | 0 | 733044736 | 912261120 |
| official | ETTm2 | 96 | 2023 | cuda:0 | 4 | 53.664 | 6.870 | 0.030 | 2576.458 | 18.0 | 1366.0 | 1476 | 0 | 733044736 | 912261120 |
| rust | ETTh1 | 192 | 2021 | cuda:1 | 4 | 722.935 | 5.529 | 31.740 | 46.249 | 513.0 | 5094.0 | 15239 | 2 | unavailable | unavailable |
| rust | ETTh1 | 192 | 2022 | cuda:0 | 4 | 360.062 | 4.314 | 25.464 | 92.925 | 18.0 | 4577.0 | 7846 | 0 | unavailable | unavailable |
| rust | ETTh1 | 192 | 2023 | cuda:0 | 4 | 359.125 | 4.322 | 26.113 | 93.169 | 18.0 | 4578.0 | 7838 | 1 | unavailable | unavailable |
| rust | ETTh1 | 336 | 2021 | cuda:1 | 4 | 958.777 | 7.323 | 32.087 | 34.273 | 535.0 | 6800.0 | 19995 | 1 | unavailable | unavailable |
| rust | ETTh1 | 336 | 2022 | cuda:0 | 4 | 508.098 | 6.021 | 25.759 | 64.709 | 18.0 | 6273.0 | 10834 | 0 | unavailable | unavailable |
| rust | ETTh1 | 336 | 2023 | cuda:0 | 4 | 512.101 | 6.010 | 25.924 | 64.203 | 18.0 | 6306.0 | 10919 | 0 | unavailable | unavailable |
| rust | ETTh1 | 720 | 2021 | cuda:1 | 7 | 2806.569 | 19.939 | 63.377 | 19.544 | 513.0 | 11504.0 | 57760 | 0 | unavailable | unavailable |
| rust | ETTh1 | 720 | 2022 | cuda:0 | 5 | 1164.990 | 12.435 | 34.295 | 33.638 | 18.0 | 10977.0 | 24248 | 0 | unavailable | unavailable |
| rust | ETTh1 | 720 | 2023 | cuda:0 | 7 | 1624.118 | 17.415 | 50.066 | 33.802 | 18.0 | 11010.0 | 33860 | 1 | unavailable | unavailable |
| rust | ETTh1 | 96 | 2021 | cuda:1 | 4 | 564.778 | 4.286 | 31.581 | 59.879 | 513.0 | 4080.0 | 12062 | 1 | unavailable | unavailable |
| rust | ETTh1 | 96 | 2022 | cuda:0 | 4 | 272.055 | 3.235 | 25.059 | 124.379 | 18.0 | 3585.0 | 6056 | 0 | unavailable | unavailable |
| rust | ETTh1 | 96 | 2023 | cuda:0 | 4 | 272.736 | 3.231 | 25.195 | 124.070 | 18.0 | 3586.0 | 6072 | 1 | unavailable | unavailable |
| rust | ETTh2 | 192 | 2021 | cuda:0 | 4 | 357.910 | 4.313 | 25.322 | 93.481 | 18.0 | 4545.0 | 7801 | 0 | unavailable | unavailable |
| rust | ETTh2 | 192 | 2022 | cuda:0 | 4 | 359.096 | 4.307 | 25.605 | 93.174 | 18.0 | 4577.0 | 7830 | 1 | unavailable | unavailable |
| rust | ETTh2 | 192 | 2023 | cuda:1 | 4 | 719.076 | 5.594 | 31.747 | 46.499 | 513.0 | 5104.0 | 15169 | 0 | unavailable | unavailable |
| rust | ETTh2 | 336 | 2021 | cuda:0 | 5 | 636.283 | 7.509 | 32.823 | 64.620 | 18.0 | 6305.0 | 13582 | 0 | unavailable | unavailable |
| rust | ETTh2 | 336 | 2022 | cuda:1 | 4 | 955.714 | 7.288 | 31.882 | 34.381 | 513.0 | 6800.0 | 19920 | 2 | unavailable | unavailable |
| rust | ETTh2 | 336 | 2023 | cuda:0 | 8 | 1021.834 | 12.093 | 55.914 | 64.447 | 18.0 | 6305.0 | 21848 | 0 | unavailable | unavailable |
| rust | ETTh2 | 720 | 2021 | cuda:1 | 6 | 2402.469 | 17.066 | 50.800 | 19.565 | 513.0 | 11472.0 | 49364 | 2 | unavailable | unavailable |
| rust | ETTh2 | 720 | 2022 | cuda:0 | 4 | 932.650 | 9.971 | 26.643 | 33.601 | 18.0 | 10977.0 | 19418 | 0 | unavailable | unavailable |
| rust | ETTh2 | 720 | 2023 | cuda:0 | 4 | 932.833 | 9.965 | 26.809 | 33.595 | 18.0 | 11009.0 | 19418 | 0 | unavailable | unavailable |
| rust | ETTh2 | 96 | 2021 | cuda:1 | 4 | 569.648 | 4.285 | 31.762 | 59.360 | 513.0 | 4080.0 | 12155 | 0 | unavailable | unavailable |
| rust | ETTh2 | 96 | 2022 | cuda:0 | 4 | 272.279 | 3.243 | 25.480 | 124.285 | 18.0 | 3585.0 | 6067 | 0 | unavailable | unavailable |
| rust | ETTh2 | 96 | 2023 | cuda:1 | 4 | 571.769 | 4.304 | 32.913 | 59.141 | 513.0 | 4132.0 | 12222 | 1 | unavailable | unavailable |
| rust | ETTm1 | 192 | 2021 | cuda:0 | 4 | 1474.874 | 18.023 | 27.297 | 93.057 | 18.0 | 4610.0 | 30410 | 1 | unavailable | unavailable |
| rust | ETTm1 | 192 | 2022 | cuda:1 | 4 | 2954.475 | 23.202 | 33.518 | 46.428 | 513.0 | 5104.0 | 60164 | 1 | unavailable | unavailable |
| rust | ETTm1 | 192 | 2023 | cuda:0 | 4 | 1468.315 | 18.031 | 27.550 | 93.478 | 18.0 | 4577.0 | 30281 | 0 | unavailable | unavailable |
| rust | ETTm1 | 336 | 2021 | cuda:0 | 4 | 2120.586 | 26.437 | 28.501 | 64.449 | 18.0 | 6306.0 | 43482 | 0 | unavailable | unavailable |
| rust | ETTm1 | 336 | 2022 | cuda:1 | 4 | 3922.938 | 31.576 | 34.476 | 34.820 | 533.0 | 6820.0 | 79659 | 1 | unavailable | unavailable |
| rust | ETTm1 | 336 | 2023 | cuda:0 | 4 | 2111.592 | 26.386 | 29.069 | 64.727 | 18.0 | 6305.0 | 43316 | 0 | unavailable | unavailable |
| rust | ETTm1 | 720 | 2021 | cuda:0 | 4 | 4042.160 | 49.268 | 31.997 | 33.434 | 18.0 | 11009.0 | 82363 | 1 | unavailable | unavailable |
| rust | ETTm1 | 720 | 2022 | cuda:1 | 5 | 8552.408 | 70.170 | 50.328 | 19.747 | 513.0 | 11529.0 | 173120 | 1 | unavailable | unavailable |
| rust | ETTm1 | 720 | 2023 | cuda:0 | 5 | 5019.666 | 61.690 | 42.735 | 33.665 | 18.0 | 10978.0 | 102383 | 1 | unavailable | unavailable |
| rust | ETTm1 | 96 | 2021 | cuda:0 | 4 | 1106.438 | 13.176 | 26.712 | 124.381 | 18.0 | 3586.0 | 22944 | 1 | unavailable | unavailable |
| rust | ETTm1 | 96 | 2022 | cuda:1 | 5 | 2901.759 | 21.656 | 42.318 | 59.260 | 513.0 | 4132.0 | 59230 | 1 | unavailable | unavailable |
| rust | ETTm1 | 96 | 2023 | cuda:0 | 5 | 1382.508 | 16.431 | 34.367 | 124.470 | 18.0 | 3585.0 | 28671 | 0 | unavailable | unavailable |
| rust | ETTm2 | 192 | 2021 | cuda:1 | 4 | 2898.573 | 22.874 | 33.472 | 47.326 | 18.0 | 4737.0 | 14937 | 0 | unavailable | unavailable |
| rust | ETTm2 | 192 | 2022 | cuda:0 | 4 | 1468.042 | 18.057 | 27.318 | 93.498 | 18.0 | 4578.0 | 30275 | 0 | unavailable | unavailable |
| rust | ETTm2 | 192 | 2023 | cuda:0 | 4 | 1489.823 | 18.536 | 27.334 | 92.129 | 186.0 | 4905.0 | 23415 | 2 | unavailable | unavailable |
| rust | ETTm2 | 336 | 2021 | cuda:1 | 4 | 3843.048 | 30.459 | 35.207 | 35.545 | 18.0 | 6305.0 | 78081 | 1 | unavailable | unavailable |
| rust | ETTm2 | 336 | 2022 | cuda:0 | 4 | 2138.270 | 26.949 | 28.524 | 63.919 | 186.0 | 6473.0 | 43864 | 0 | unavailable | unavailable |
| rust | ETTm2 | 336 | 2023 | cuda:0 | 4 | 2149.837 | 27.173 | 28.721 | 63.573 | 186.0 | 6473.0 | 44086 | 1 | unavailable | unavailable |
| rust | ETTm2 | 720 | 2021 | cuda:1 | 4 | 6719.544 | 54.264 | 37.811 | 20.102 | 18.0 | 11009.0 | 135947 | 0 | unavailable | unavailable |
| rust | ETTm2 | 720 | 2022 | cuda:0 | 5 | 5066.768 | 63.146 | 42.383 | 33.352 | 186.0 | 11177.0 | 103349 | 0 | unavailable | unavailable |
| rust | ETTm2 | 720 | 2023 | cuda:0 | 4 | 3846.697 | 50.450 | 31.823 | 35.135 | 186.0 | 11177.0 | 78452 | 0 | unavailable | unavailable |
| rust | ETTm2 | 96 | 2021 | cuda:1 | 4 | 2289.504 | 17.260 | 32.519 | 60.076 | 538.0 | 4105.0 | 46740 | 0 | unavailable | unavailable |
| rust | ETTm2 | 96 | 2022 | cuda:0 | 4 | 1105.444 | 13.144 | 26.736 | 124.492 | 18.0 | 3586.0 | 22923 | 0 | unavailable | unavailable |
| rust | ETTm2 | 96 | 2023 | cuda:0 | 4 | 1119.306 | 13.190 | 26.470 | 122.946 | 18.0 | 3586.0 | 23197 | 0 | unavailable | unavailable |
| rust | cement | 15 | 2021 | cuda:0 | 7 | 12132.425 | 85.767 | 69.979 | 173.248 | 544.0 | 3642.0 | 105782 | 0 | unavailable | unavailable |
| rust | cement | 15 | 2022 | cuda:1 | 6 | 22013.724 | 100.735 | 65.872 | 81.765 | 28.0 | 3052.0 | 295717 | 0 | unavailable | unavailable |
| rust | cement | 15 | 2023 | cuda:0 | 8 | 13850.401 | 97.726 | 84.008 | 173.484 | 543.0 | 3482.0 | 280643 | 0 | unavailable | unavailable |
| rust | cement | 30 | 2021 | cuda:0 | 4 | 7376.449 | 52.750 | 33.706 | 162.470 | 619.0 | 3610.0 | 149312 | 1 | unavailable | unavailable |
| rust | cement | 30 | 2022 | cuda:1 | 5 | 19428.735 | 91.323 | 53.765 | 77.085 | 28.0 | 3020.0 | 390839 | 1 | unavailable | unavailable |
| rust | cement | 30 | 2023 | cuda:0 | 4 | 7379.279 | 52.567 | 33.920 | 162.416 | 619.0 | 3578.0 | 149363 | 0 | unavailable | unavailable |
| rust | cement | 60 | 2021 | cuda:0 | 4 | 8253.613 | 59.603 | 35.928 | 144.792 | 618.0 | 3951.0 | 42544 | 0 | unavailable | unavailable |
| rust | cement | 60 | 2022 | cuda:1 | 4 | 17055.389 | 79.029 | 41.654 | 70.040 | 28.0 | 3436.0 | 85976 | 0 | unavailable | unavailable |
| rust | cement | 60 | 2023 | cuda:0 | 4 | 8271.473 | 59.764 | 35.458 | 144.476 | 543.0 | 3866.0 | 167305 | 0 | unavailable | unavailable |
