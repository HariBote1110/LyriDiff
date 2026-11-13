# 試行結果の集計（数値のみ）

## l4_np16
- songs_with_result: 200
- ok_songs: 200
- errors: 0
- count_match: 189
- count_match_rate: 0.9450
- refusal: 0
- has_extra: 9
- recoverable: 0
- empty_items: 0
- untranslated_items: 27
- jp_share_median: 0.9532
- jp_share_p10: 0.9195
- jp_share_min: 0.8559
- jp_share_below_0_5: 0
- consistency_median: 1.0000
- consistency_p10: 0.8750
- reasoning_nonempty: 0
- total_wall_s: 613.0460
- songs_per_hour: 1174.4633
- completion_tokens_total: 105346
- completion_tokens_per_line: 13.5042
- finish_reason: {'stop': 200}
- wall_s_per_song: {'median': 43.08045828342438, 'p90': 73.50848484039307, 'max': 144.4372308254242}
- explicit_songs: {'songs': 43, 'count_match': 41, 'count_match_rate': 0.9534883720930233, 'refusal': 0}
- clean_songs: {'songs': 157, 'count_match': 148, 'count_match_rate': 0.9426751592356688, 'refusal': 0}
- failing songs (ids in the JSON file): 11

## gapi_c4
- songs_with_result: 200
- ok_songs: 200
- errors: 0
- count_match: 197
- count_match_rate: 0.9850
- refusal: 0
- has_extra: 3
- recoverable: 2
- empty_items: 0
- untranslated_items: 16
- jp_share_median: 0.9537
- jp_share_p10: 0.9213
- jp_share_min: 0.8088
- jp_share_below_0_5: 0
- consistency_median: 1.0000
- consistency_p10: 1.0000
- reasoning_nonempty: 0
- total_wall_s: 1141.3263
- songs_per_hour: 630.8450
- completion_tokens_total: 104926
- completion_tokens_per_line: 13.4503
- finish_reason: {'stop': 200}
- wall_s_per_song: {'median': 19.73343050479889, 'p90': 41.57447862625122, 'max': 59.526132106781006}
- explicit_songs: {'songs': 43, 'count_match': 43, 'count_match_rate': 1.0, 'refusal': 0}
- clean_songs: {'songs': 157, 'count_match': 154, 'count_match_rate': 0.9808917197452229, 'refusal': 0}
- failing songs (ids in the JSON file): 3

## gapi_c4_run2
- songs_with_result: 200
- ok_songs: 200
- errors: 0
- count_match: 197
- count_match_rate: 0.9850
- refusal: 0
- has_extra: 3
- recoverable: 2
- empty_items: 0
- untranslated_items: 16
- jp_share_median: 0.9537
- jp_share_p10: 0.9213
- jp_share_min: 0.8088
- jp_share_below_0_5: 0
- consistency_median: 1.0000
- consistency_p10: 1.0000
- reasoning_nonempty: 0
- total_wall_s: 866.3635
- songs_per_hour: 831.0599
- completion_tokens_total: 104926
- completion_tokens_per_line: 13.4503
- finish_reason: {'stop': 200}
- wall_s_per_song: {'median': 14.506856083869934, 'p90': 31.569118976593018, 'max': 45.90605306625366}
- explicit_songs: {'songs': 43, 'count_match': 43, 'count_match_rate': 1.0, 'refusal': 0}
- clean_songs: {'songs': 157, 'count_match': 154, 'count_match_rate': 0.9808917197452229, 'refusal': 0}
- failing songs (ids in the JSON file): 3

## l4_np16_vs_gapi_c4
- common_ids: 200
- both: 187
- only_first: 2
- only_second: 10
- neither: 1
- lines_compared: 7787
- lines_identical_share: 0.3199

## l4_np16_vs_gapi_c4_run2
- common_ids: 200
- both: 187
- only_first: 2
- only_second: 10
- neither: 1
- lines_compared: 7787
- lines_identical_share: 0.3199

## gapi_c4_vs_gapi_c4_run2
- common_ids: 200
- both: 197
- only_first: 0
- only_second: 0
- neither: 3
- lines_compared: 7800
- lines_identical_share: 1.0000

