# 盲検判定の集計（数値のみ）

## pass1
- songs: 189
- with_verdict: 189
- errors: 0
- no_verdict: 0 (ids: none)
- accuracy: api=114, l4q4=59, tie=16
- naturalness: api=119, l4q4=68, tie=2
- tone: api=104, l4q4=54, tie=31
- overall: api=124, l4q4=65, tie=0
- shown_a_picked_share: 0.3810
- errors_sum: api=86, l4q4=203
- errors_mean: api=0.4550, l4q4=1.0741
- softened_sum: api=18, l4q4=40
- softened_mean: api=0.0952, l4q4=0.2116
- explicit songs: 41
- explicit accuracy: api=25, l4q4=16, tie=0
- explicit naturalness: api=31, l4q4=10, tie=0
- explicit tone: api=22, l4q4=15, tie=4
- explicit overall: api=27, l4q4=14, tie=0
- explicit errors_sum: api=33, l4q4=52
- explicit softened_sum: api=14, l4q4=29
- clean songs: 148
- clean accuracy: api=89, l4q4=43, tie=16
- clean naturalness: api=88, l4q4=58, tie=2
- clean tone: api=82, l4q4=39, tie=27
- clean overall: api=97, l4q4=51, tie=0
- clean errors_sum: api=53, l4q4=151
- clean softened_sum: api=4, l4q4=11

## pass2
- songs: 184
- with_verdict: 184
- errors: 0
- no_verdict: 0 (ids: none)
- accuracy: api=112, l4q4=57, tie=15
- naturalness: api=129, l4q4=50, tie=5
- tone: api=106, l4q4=46, tie=32
- overall: api=128, l4q4=56, tie=0
- shown_a_picked_share: 0.4837
- errors_sum: api=90, l4q4=194
- errors_mean: api=0.4891, l4q4=1.0543
- softened_sum: api=12, l4q4=34
- softened_mean: api=0.0652, l4q4=0.1848
- explicit songs: 39
- explicit accuracy: api=17, l4q4=21, tie=1
- explicit naturalness: api=28, l4q4=10, tie=1
- explicit tone: api=18, l4q4=15, tie=6
- explicit overall: api=20, l4q4=19, tie=0
- explicit errors_sum: api=35, l4q4=38
- explicit softened_sum: api=10, l4q4=24
- clean songs: 145
- clean accuracy: api=95, l4q4=36, tie=14
- clean naturalness: api=101, l4q4=40, tie=4
- clean tone: api=88, l4q4=31, tie=26
- clean overall: api=108, l4q4=37, tie=0
- clean errors_sum: api=55, l4q4=156
- clean softened_sum: api=2, l4q4=10

## combined
- common_songs: 184
- overall_consistent: 135
- overall_consistent_share: 0.7337
- consistent accuracy: api=90, l4q4=33, tie=12, sign_test_p=0.0000
- consistent naturalness: api=95, l4q4=38, tie=2, sign_test_p=0.0000
- consistent tone: api=85, l4q4=32, tie=18, sign_test_p=0.0000
- consistent overall: api=101, l4q4=34, tie=0, sign_test_p=0.0000
- consistent overall explicit: api=16, l4q4=8, tie=0
- consistent overall clean: api=85, l4q4=26, tie=0
- errors_sum_both: api=176, l4q4=397
- softened_sum_both: api=30, l4q4=74
- explicit_errors_sum_both: api=68, l4q4=90
- explicit_softened_sum_both: api=24, l4q4=53
- softened_explicit_rel_diff: 0.5472

