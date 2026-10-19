| agent | omr_weak_nontrivial | omr_strong_nontrivial | omr_weak_opening | omr_weak_midgame | omr_weak_endgame | total_errors | vs_solver_p1_w | vs_solver_p1_d | vs_solver_p1_l | elo | elo_ci_lo | elo_ci_hi | ms_per_move | ms_per_move_source | training_games | training_wallclock_min |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| random | 0.397 | 0.294 | 0.357 | 0.393 | 0.448 | 1271 | 0 | 0 | 50 | 0.000 | 0.000 | 0.000 | 0.001 | GPU bos, ayri olcum (M7) | - | - |
| heuristic | 0.742 | 0.676 | 0.664 | 0.716 | 0.861 | 544 | 0 | 0 | 50 | 558.187 | 477.445 | 638.052 | 0.014 | GPU bos, ayri olcum (M7) | - | - |
| minimax2 | 0.816 | 0.760 | 0.705 | 0.854 | 0.911 | 388 | 0 | 0 | 50 | 704.415 | 630.103 | 779.691 | 0.968 | exp_search_scaling.py (GPU bos) | - | - |
| minimax4 | 0.838 | 0.789 | 0.740 | 0.875 | 0.920 | 341 | 0 | 0 | 50 | 742.039 | 672.830 | 819.719 | 11.291 | exp_search_scaling.py (GPU bos) | - | - |
| minimax6 | 0.863 | 0.825 | 0.772 | 0.892 | 0.944 | 288 | 1 | 4 | 45 | 782.958 | 710.855 | 854.087 | 118.271 | exp_search_scaling.py (GPU bos) | - | - |
| td_linear | 0.729 | 0.652 | 0.630 | 0.759 | 0.820 | 570 | 0 | 0 | 50 | 462.371 | 396.513 | 528.297 | 6.340 | GPU bos, ayri olcum (M7) | 300032 | 44.377 |
| td_cnn_d1 | 0.897 | 0.814 | 0.856 | 0.890 | 0.953 | 217 | 12 | 11 | 27 | 911.982 | 841.825 | 991.962 | 2.620 | exp_search_scaling.py (GPU bos) | 300032 | 82.451 |
| td_cnn_d3 | 0.914 | 0.802 | 0.862 | 0.922 | 0.968 | 181 | 17 | 7 | 26 | 1016.472 | 940.679 | 1099.341 | 83.919 | exp_search_scaling.py (GPU bos) | 300032 | 82.451 |
| az_s50 | 0.916 | 0.788 | 0.895 | 0.909 | 0.948 | 177 | 44 | 5 | 1 | 923.995 | 850.590 | 1003.697 | 247.698 | exp_search_scaling.py (GPU bos) [batch'siz] | 215040 | 796.958 |
| az_s200 | 0.932 | 0.806 | 0.906 | 0.925 | 0.968 | 144 | 50 | 0 | 0 | 1024.136 | 945.611 | 1107.541 | 855.962 | exp_search_scaling.py (GPU bos) [batch'siz] | 215040 | 796.958 |
| az@82dk | 0.854 | 0.728 | 0.824 | 0.852 | 0.892 | 307 | 0 | 0 | 50 | 809.949 | 737.946 | 885.493 | 86.854 | GPU bos, ayri olcum (M7) [batch'siz] | 28160 | 117.275 |
