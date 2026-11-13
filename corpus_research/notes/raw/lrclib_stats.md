# LRCLIB 統計（数値のみ）

## スキャン全体

| 項目 | 値 |
| :--- | ---: |
| tracks_visited | 34643551 |
| with_lyrics_row | 34643551 |
| no_lyrics_row | 0 |
| instrumental | 3303039 |
| empty_text | 7473 |
| has_plain | 31335323 |
| has_synced | 22120206 |
| non_empty_songs | 31333039 |
| english_candidates | 22223828 |
| english_strict | 19958548 |

## 英語候補の重複除去（strict）

- strict_rows: 19958548
- after_title_artist_dedupe: 6309257
- after_text_dedupe_keep1: 2750922
- removed_by_title_artist: 13649291
- share_removed_by_title_artist: 0.683882
- removed_by_text: 3558335
- share_removed_by_text_of_title_survivors: 0.563986
- share_removed_overall: 0.862168

## ascii_ratio のヒストグラム（非空曲）

| bin | count |
| :--- | ---: |
| 0.0-0.1 | 797304 |
| 0.1-0.2 | 768085 |
| 0.2-0.3 | 441902 |
| 0.3-0.4 | 130120 |
| 0.4-0.5 | 101645 |
| 0.5-0.6 | 88945 |
| 0.6-0.7 | 77921 |
| 0.7-0.8 | 103872 |
| 0.8-0.9 | 187256 |
| 0.9-1.0 | 28635989 |

## en_stop_ratio のヒストグラム（非空曲、0.05 刻み）

| bin | count |
| :--- | ---: |
| 0.00-0.05 | 7703031 |
| 0.05-0.10 | 488539 |
| 0.10-0.15 | 376261 |
| 0.15-0.20 | 657868 |
| 0.20-0.25 | 1586009 |
| 0.25-0.30 | 3411201 |
| 0.30-0.35 | 5350768 |
| 0.35-0.40 | 5423303 |
| 0.40-0.45 | 3729572 |
| 0.45-0.50 | 1684943 |
| 0.50-0.55 | 631809 |
| 0.55-0.60 | 177981 |
| 0.60-0.65 | 60699 |
| 0.65-0.70 | 26937 |
| 0.70-0.75 | 9080 |
| 0.75-0.80 | 5527 |
| 0.80-0.85 | 2410 |
| 0.85-0.90 | 1037 |
| 0.90-0.95 | 1008 |
| 0.95-1.00 | 5056 |

## ascii x stop の 2 次元度数（非空曲）

| row | stop <0.05 | stop 0.05-0.15 | stop 0.15-0.25 | stop >=0.25 |
| :--- | ---: | ---: | ---: | ---: |
| ascii <0.5 | 1910919 | 68986 | 65452 | 193699 |
| ascii 0.5-0.9 | 139993 | 96244 | 62432 | 159325 |
| ascii 0.9-0.97 | 1165289 | 126473 | 12610 | 24719 |
| ascii >0.97 | 4486830 | 573097 | 2103383 | 20143588 |

## keep=1 の曲

- songs: 2750922
- lines_per_song: {"n": 2750922, "mean": 40.9667, "min": 8, "p1": 10, "p10": 18, "median": 37, "p90": 68, "p99": 110, "p99_9": 156, "max": 200}
- chars_per_line: {"n": 112696323, "mean": 31.6228, "median": 30, "p90": 51, "p99": 69, "p99_9": 97, "max": 3977}
- share_lines_longer_than: {"60": 0.031547, "80": 0.003201, "100": 0.000815, "120": 0.000391}
- total_lines: 112696323
- total_unique_song_line_pairs: 77423243
- unique_line_ratio_per_song: {"median": 0.7069, "p10": 0.4667, "p90": 0.9714}
- share_has_synced: 0.595087
- distinct_artist_keys: 479548
- songs_per_artist: {"n": 479548, "mean": 5.7365, "median": 1, "p90": 10, "p99": 84, "max": 4795}
- share_songs_top100_artists: 0.030198
- share_songs_top1000_artists: 0.123903
- duration_seconds: {"n": 2750883, "median": 215, "p10": 142, "p90": 317}

## 環境

- python: "3.12.13"
- sqlite: "3.53.4"
- scan_python: "3.12.13"
- scan_sqlite: "3.53.4"
- join_direction: "tracks"
- join_timing_summary_rows_per_second: {"tracks": {"median_rows_per_second": 11718.5}, "lyrics": {"median_rows_per_second": 13103.0}}
- join_timing_chosen_by_median: "lyrics"
- chunk_size_track_ids: 100000
- scan_started_at: "2026-11-13T03:01:00"
- output_db_bytes: 48262647808
