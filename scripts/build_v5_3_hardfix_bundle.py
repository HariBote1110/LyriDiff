"""Generate a 100% original synthetic contrastive EN-JA lyric dataset & v5 bundle
targeting LyriDiff v5.2 (v5_2_soup5050_best) residual High-severity audit failure modes
for v5.3 targeted fine-tuning:
  1. Polarity & negation contrast (comparative negation, spatial antonyms, negative
     prefixes, negation inside subordinate/modal/temporal clauses)
  2. Time units, numbers & parenthesized/standalone countdowns
  3. Low-frequency colors & natural/mineral shades (anti color-drift)
  4. Omission & truncation prevention (privative prepositions, passive perfects,
     head-noun retention, complete line-final compound verbs)
  5. Voice, inversion, cross-line subject/obligation, non-causative negative
     imperatives & cooperative verbs
  6. OOV proper nouns & technical/artistic loanwords (mixed-case & standalone)
  7. Repetitive adjective/pronoun anti-collapse & anti-stutter short phrases
  8. Natural lyric idioms & multi-clause faithfulness

Usage:
  python scripts/build_v5_3_hardfix_bundle.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from lyridiff.v5.build_bundles import build_v5_bundle

# 1. Polarity & Negation minimal pairs (positive, negative)
POLARITY_PAIRS: list[tuple[tuple[str, str], tuple[str, str]]] = [
    # Comparative negation
    (("It is no better to hide than to speak", "黙って隠れる方が話すよりマシだなんてことはない"),
     ("It is much better to speak than to hide", "隠れるより話す方がずっとマシだ")),
    (("Silence is no safer than a quiet truth", "沈黙が静かな真実より安全だなんてことはない"),
     ("Silence feels safer than a quiet truth", "沈黙は静かな真実より安全に感じられる")),
    (("Running away is no easier than staying", "逃げ出すことが留まることより楽なわけがない"),
     ("Running away seems easier than staying", "逃げ出す方が留まるより楽に思える")),
    (("Tomorrow is no darker than yesterday", "明日が昨日より暗いなんてことはない"),
     ("Tomorrow looks darker than yesterday", "明日は昨日より暗く見える")),
    (("This road is no longer than the old one", "この道は古い道より長くはない"),
     ("This road is far longer than the old one", "この道は古い道よりずっと長い")),
    # Spatial & directional antonyms (outside/inside, seabed/surface, bottom/top, above/below)
    (("Standing outside the circle of warm light", "温かな光の輪の外側に立っている"),
     ("Standing inside the circle of warm light", "温かな光の輪の内側に立っている")),
    (("Sinking down to the quiet seabed below", "下の静かな海底へと沈んでいく"),
     ("Rising up to the bright sea surface above", "上の明るい海面へと浮かび上がる")),
    (("Deep at the bottom of the crystal bay", "透き通る湾の底深くで"),
     ("High on the surface of the crystal bay", "透き通る湾の水面の上で")),
    (("Locked from the outside in the pouring rain", "土砂降りの雨の中で外側から鍵をかけられた"),
     ("Locked from the inside against the cold rain", "冷たい雨を遮って内側から鍵をかけた")),
    (("Drifting beneath the frozen winter waves", "凍てつく冬の波の下を漂っている"),
     ("Gliding above the frozen winter waves", "凍てつく冬の波の上を滑っていく")),
    (("Hidden under the floor of the silent hall", "静かなホールの床の下に隠されている"),
     ("Resting on the roof of the silent hall", "静かなホールの屋根の上に置かれている")),
    # Negative prefixes (un-, in-, im-, dis-, -less)
    (("As if the whole evening were unreal", "まるでこの夜すべてが非現実であるかのように"),
     ("As if the whole evening were finally real", "まるでこの夜すべてがついに現実であるかのように")),
    (("An unbroken promise shining in the dark", "暗闇の中で輝く壊れていない約束"),
     ("A broken promise scattered in the dark", "暗闇の中に砕け散った約束")),
    (("Walking unafraid through the narrow alley", "狭い路地を恐れずに歩いていく"),
     ("Walking afraid through the narrow alley", "狭い路地を怯えながら歩いていく")),
    (("Unseen footsteps echoing down the stairs", "階段に響く目に見えない足音"),
     ("Visible footprints leading down the stairs", "階段へと続く目に見える足跡")),
    (("A motionless lake reflecting the silver moon", "銀色の月を映す微動だにしない湖"),
     ("A restless lake reflecting the silver moon", "銀色の月を映す落ち着かない湖")),
    (("An impossible dream kept alive in winter", "冬の中で生かし続けた不可能な夢"),
     ("A possible dream kept alive in winter", "冬の中で生かし続けた実現可能な夢")),
    (("Endless whispers fading into the dawn", "夜明けへと消えていく終わりのない囁き"),
     ("Brief whispers fading into the dawn", "夜明けへと消えていく束の間の囁き")),
    # Negation inside subordinate, modal & temporal clauses
    (("Until the day the rain stops falling", "雨が降らなくなるその日まで"),
     ("Until the day the rain does not fall", "雨が降らないその日まで")),
    (("Until the hour the bells don't ring", "鐘が鳴らなくなるその時刻まで"),
     ("Until the hour the bells ring loud", "鐘が高らかに鳴り響くその時刻まで")),
    (("Although it might not look like a victory", "勝利のようには見えないかもしれないけれど"),
     ("Although it might look like a quiet victory", "静かな勝利のように見えるかもしれないけれど")),
    (("Although it may not feel like enough today", "今日は十分だとは感じられないかもしれないけれど"),
     ("Although it may feel like enough today", "今日は十分だと感じられるかもしれないけれど")),
    (("Even when the lanterns don't glow tonight", "今夜ランタンが灯らないときでさえ"),
     ("Even when the lanterns glow bright tonight", "今夜ランタンが明るく灯るときでさえ")),
    (("Before the embers don't burn anymore", "残り火がもう燃えなくなる前に"),
     ("While the embers still burn in the hearth", "炉の残り火がまだ燃えているあいだに")),
    (("I can hear your footsteps on the gravel", "砂利の上の君の足音が聞こえる"),
     ("I cannot hear your footsteps on the gravel", "砂利の上の君の足音は聞こえない")),
    (("You are still waiting by the harbor gate", "君はまだ港の門のそばで待っている"),
     ("You are no longer waiting by the harbor gate", "君はもう港の門のそばでは待っていない")),
    (("There is someone calling from the balcony", "バルコニーから誰かが呼んでいる"),
     ("There is nobody calling from the balcony", "バルコニーから呼んでいる人は誰もいない")),
    (("With your lantern I can find the path", "君のランタンがあれば道を見つけられる"),
     ("Without your lantern I lose the path", "君のランタンがなければ道を見失う")),
    (("I won't pretend that the ache is gone", "痛みが消えたふりなんてしない"),
     ("I still pretend that the ache is gone", "痛みが消えたふりをまだ続けている")),
    (("Never turn away from the rising tide", "押し寄せる潮から決して目を背けるな"),
     ("Always turn toward the rising tide", "押し寄せる潮へいつも顔を向けろ")),
    (("Not a single cloud crosses the moon", "月を横切る雲は一つもない"),
     ("Every dark cloud crosses the moon", "暗い雲がすべて月を横切っていく")),
    (("I haven't lost the letter you wrote", "君が書いた手紙をなくしてはいない"),
     ("I have lost the letter you wrote", "君が書いた手紙をなくしてしまった")),
]

# 2. Time Units, Numbers & Countdowns (preserving exact unit & numeral)
TIME_NUM_LINES: list[tuple[str, str]] = [
    ("I will return in a day or two", "1、2日のうちに戻ってくるよ"),
    ("We'll meet again in a day or two", "1、2日のうちにまた会おう"),
    ("The snow will melt in a day", "雪は1日で溶けるだろう"),
    ("I'll be gone in a day", "あと1日で僕は去ってしまう"),
    ("Wait for me in a day or three", "1日か3日のうちに僕を待っていて"),
    ("In an hour the train will leave", "1時間後に列車は出発する"),
    ("In two hours the fog will clear", "2時間後には霧が晴れるだろう"),
    ("In ten minutes the lights go out", "10分後に明かりが消える"),
    ("Five seconds left until the spark", "火花が散るまであと5秒"),
    ("Three weeks passed without a letter", "手紙もないまま3週間が過ぎた"),
    ("Four months later the harbor froze", "4ヶ月後、港は凍りついた"),
    ("Seven years carved into the timber", "木材に刻まれた7年間"),
    ("A hundred thousand lanterns lit the hill", "十万の灯りが丘を照らした"),
    ("A hundred thousand voices sang as one", "十万の声が一つになって歌った"),
    ("A million raindrops hit the tin roof", "百万の雨粒がトタン屋根を叩く"),
    ("Ten thousand steps across the valley", "谷を越える一万歩"),
    ("(Ten)", "（10）"),
    ("(Nine)", "（9）"),
    ("(Eight)", "（8）"),
    ("(Seven)", "（7）"),
    ("(Six, five, four, three, two, one!)", "（6、5、4、3、2、1！）"),
    ("(Ten, nine, eight, seven)", "（10、9、8、7）"),
    ("(Three, two, one, launch!)", "（3、2、1、発射！）"),
    ("Ten, nine, eight, the engine roars", "10、9、8、エンジンが轟く"),
    ("Seven, six, five, we leave the shore", "7、6、5、僕らは岸を離れる"),
    ("Four, three, two, one, into the sky", "4、3、2、1、大空の中へ"),
    ("One single lantern, not a crowd", "群衆ではなく、たった一つの灯り"),
    ("Only one traveler crossed the ridge", "尾根を越えたのはたった一人の旅人"),
    ("Zero regrets when the curtain falls", "幕が下りるとき後悔はゼロだ"),
    ("Twenty-four hours before the ferry sails", "フェリーが出航する24時間前"),
    ("Twelve chimes echo through the courtyard", "12回の鐘の音が中庭に響く"),
    ("Half a minute before the signal turns", "信号が変わる30秒前"),
]

# 3. Low-Frequency Colors & Natural/Mineral Shades (strict hue fidelity)
COLOR_MINERAL_LINES: list[tuple[str, str]] = [
    ("A canvas painted in deep azure hue", "深い紺碧の色合いで描かれたキャンバス"),
    ("An azure ribbon drifting through the night", "夜の中を漂う紺碧のリボン"),
    ("Azure petals blooming beneath the rain", "雨の下で咲く紺碧の花びら"),
    ("Shining in bright aquamarine light", "鮮やかなアクアマリンの光に輝いて"),
    ("Refracted through clear aquamarine glass", "透き通ったアクアマリンのガラスに屈折して"),
    ("Cerulean skies stretching past the harbor", "港の彼方まで広がるセルリアンブルーの空"),
    ("Indigo shadows gathering on the pier", "桟橋に集まる藍色の影"),
    ("Cobalt waves breaking against the cliff", "崖に砕け散るコバルトブルーの波"),
    ("Turquoise tides shimmering at noon", "正午にきらめくターコイズの潮"),
    ("Sapphire sparks dancing over the bay", "湾の上で踊るサファイア色の火花"),
    ("Teal reflections along the stone canal", "石造りの運河に映る青緑の反射"),
    ("Crimson banners waving in the autumn wind", "秋風になびく深紅の旗"),
    ("Scarlet leaves covering the garden path", "庭の小道を覆う緋色の落ち葉"),
    ("Amber lanterns glowing beside the bridge", "橋のたもとで灯る琥珀色のランタン"),
    ("Ochre cliffs warming in the late sun", "傾いた陽に温まる黄土色の崖"),
    ("Emerald moss clinging to the old gate", "古い門に絡みつくエメラルド色の苔"),
    ("Violet clouds drifting above the spire", "尖塔の上を流れるすみれ色の雲"),
    ("Lavender mist settling on the meadow", "草原に降りてくるラベンダー色の霧"),
    ("Silver frost glittering on the iron rail", "鉄の手すりで輝く銀色の霜"),
    ("Ivory keys waiting in the quiet room", "静かな部屋で待つ象牙色の鍵盤"),
    ("Obsidian water beneath a starless sky", "星のない空の下の黒曜石のような水面"),
    ("Charcoal smoke curling from the chimney", "煙突から立ち上る炭色の煙"),
    ("Golden dust floating in the hallway", "廊下に漂う金色の塵"),
    ("Don't leave this canvas in black and white", "このキャンバスを白黒のままにしないで"),
    ("Never let the world stay black and white", "世界を白黒のままには決してさせない"),
    ("Colored in blue and white across the sky", "空いっぱいに青と白で彩られた"),
    ("Painted in red and gold at dusk", "黄昏に赤と金で彩られた"),
    ("Tinted in blue and yellow by the lamp", "ランプに青と黄色く染められた"),
]

# 4. Omission & Truncation Prevention
OMISSION_COMPLETION_LINES: list[tuple[str, str]] = [
    # Privative prepositions (out of, without, free of)
    ("Out of sight and out of mind forever", "視界からも意識からも永遠に消えて"),
    ("Out of reach and out of time tonight", "手の届かない場所で、時間切れの今夜"),
    ("Out of breath yet still climbing higher", "息が切れながらもなお高く登り続ける"),
    ("Without a compass and without a map", "羅針盤もなく、地図も持たずに"),
    ("Free of doubt and free of sorrow", "疑いもなく、悲しみからも解き放たれて"),
    # Passive perfect predicates (never drop main verb)
    ("Because I've been told to wait here", "ここで待つようにと言われたから"),
    ("Because I've been shown the hidden door", "隠された扉を見せられたから"),
    ("Because we've been warned about the storm", "嵐について警告を受けていたから"),
    ("Because I've been asked to keep the secret", "秘密を守るようにと頼まれたから"),
    ("Ever since I've been called back home", "家へ呼び戻されてからずっと"),
    # Head-noun preservation in relative/wh-clauses
    ("I can't describe what this feeling is inside", "胸の中にあるこの感情を言葉にできない"),
    ("I can't forget what that promise meant to us", "あの約束が僕らにとって何を意味したか忘れられない"),
    ("You were the one who taught me a better way", "もっと良い道を僕に教えてくれたのは君だった"),
    ("I'm moving to the coast to be with you", "君と一緒にいるために海辺へ引っ越すよ"),
    ("There's nothing here to ease the heavy weight", "この重い負担を和らげるものはここには何もない"),
    ("It's the way we feel on a quiet night", "それが静かな夜に僕らが感じていることだ"),
    ("Not long ago we walked along this pier", "つい少し前、僕らはこの桟橋を歩いた"),
    # Complete line-final predicates & compound verbs (anti-truncation)
    ("All the letters I've sent across the sea", "海を越えて僕が送ったすべての手紙"),
    ("All the wishes I've sealed inside this box", "この箱の中に封じ込めたすべての願い"),
    ("The rain rinsed out the dust from the glass", "雨がガラスの埃をきれいに洗い流した"),
    ("The waves washed away the footprints in sand", "波が砂の上の足跡をすべて洗い流していく"),
    ("I can let the heavy sorrow drift away", "重い悲しみを遠くへ流し去ることができる"),
    ("I'll follow your lantern under the starlight", "星明かりの下で君のランタンを追いかけるよ"),
    ("Even if it feels just like a fleeting dream", "たとえそれが儚い夢のように感じられても"),
    ("Though I can only stay imagining you here", "君がここにいると想像して留まることしかできなくても"),
    ("I'll color the whole harbor for you tonight", "今夜、君のために港じゅうを彩るよ"),
    ("I don't want this quiet moment to end", "この静かな瞬間を終わらせたくない"),
    ("The sky is holding back the coming rain", "空は今にも降りそうな雨を堪えている"),
    ("Shadows cover the garden wall at dusk", "黄昏に影が庭の壁を覆い隠す"),
]

# 5. Voice, Inversion, Cross-line Subject, Negative Imperatives & Cooperative Verbs
VOICE_ROLE_PAIRS: list[tuple[tuple[str, str], tuple[str, str]]] = [
    # Inverted prepositional clauses (preserve dependency direction)
    (("Upon this hope my whole future depends", "僕の未来のすべてはこの希望にかかっている"),
     ("This hope depends upon our steady hands", "この希望は僕らの確かな手にかかっている")),
    (("On that quiet promise our dreams rely", "僕らの夢はその静かな約束に頼っている"),
     ("That quiet promise relies on our trust", "その静かな約束は僕らの信頼に支えられている")),
    (("In her voice my courage is anchored", "僕の勇気は彼女の声に支えられている"),
     ("My voice anchors her courage in the storm", "僕の声が嵐の中で彼女の勇気を支える")),
    # Cross-line subject & obligation (never turn into imperative)
    (("Now she's telling me she has to leave", "今、彼女は自分が去らなければならないと僕に言っている"),
     ("Now she's telling me to leave the room", "今、彼女は部屋から出て行けと僕に言っている")),
    (("He whispered to me he had to go away", "彼は自分が行かなければならないと僕に囁いた"),
     ("He whispered to me to go away tonight", "彼は今夜立ち去るようにと僕に囁いた")),
    (("They told us they must cross the river", "彼らは自分たちが川を渡らなければならないと僕らに告げた"),
     ("They told us to cross the river at dawn", "彼らは夜明けに川を渡れと僕らに告げた")),
    # Non-causative negative imperatives vs causative
    (("Please don't regret the autumn we shared", "どうか僕らが過ごした秋を後悔しないで"),
     ("Please don't make me regret this choice", "どうかこの選択を僕に後悔させないで")),
    (("Please don't forget the song we sang", "どうか僕らが歌った歌を忘れないで"),
     ("Please don't make me forget your name", "どうか君の名前を僕に忘れさせないで")),
    (("Don't doubt the light ahead of us", "僕らの前にある光を疑わないで"),
     ("Don't make me doubt the light ahead", "前にある光を僕に疑わせないで")),
    (("Don't abandon the harbor before sunrise", "日の出の前に港を離れないで"),
     ("Don't force them to abandon the harbor", "彼らに港を離れさせないで")),
    # Cooperative verbs (never flip to adversarial/mutual combat)
    (("We'll stand up and fight until the end", "僕らは立ち上がって最後まで戦い抜く"),
     ("We won't fight against each other anymore", "僕らはもうお互いに争い合ったりしない")),
    (("Side by side we will fight through the storm", "肩を並べて僕らは嵐を戦い抜く"),
     ("They fought each other in the dark alley", "彼らは暗い路地でお互いに戦い合った")),
    (("Together we'll endure and fight for dawn", "一緒に耐え抜いて夜明けのために戦おう"),
     ("Never turn around and fight your own friend", "決して振り向いて自分の友と争うな")),
    # Classic active vs passive & agent swap
    (("Forgotten and ignored by the busy town", "忙しい街に忘れ去られ、無視されて"),
     ("Ignoring every warning from the busy town", "忙しい街からの警告をすべて無視して")),
    (("I let the paper boat drift down the stream", "僕は紙の小舟を川の流れに任せて流した"),
     ("The paper boat drifted down the stream alone", "紙の小舟は独りで川の流れを漂っていった")),
    (("You pushed me away in the winter rain", "冬の雨の中で君は僕を突き放した"),
     ("I was pushed away in the winter rain", "冬の雨の中で僕は突き放された")),
    (("The wind carried our lanterns past the hill", "風が僕らのランタンを丘の向こうへ運んだ"),
     ("Our lanterns were carried past the hill by wind", "僕らのランタンは風に丘の向こうへ運ばれた")),
    (("I forgave you before the harbor bell rang", "港の鐘が鳴る前に僕は君を許した"),
     ("You forgave me before the harbor bell rang", "港の鐘が鳴る前に君は僕を許してくれた")),
    (("She saved me from the freezing current", "凍える潮流から彼女が僕を救ってくれた"),
     ("I saved her from the freezing current", "凍える潮流から僕が彼女を救った")),
    (("The storm broke the wooden pier at midnight", "真夜中に嵐が木造の桟橋を壊した"),
     ("The wooden pier was broken by the storm", "木造の桟橋は嵐によって壊された")),
]

# 6. OOV Proper Nouns & Technical/Artistic Loanwords (mixed-case & standalone)
OOV_LOANWORD_LINES: list[tuple[str, str]] = [
    ("Lithograph", "リトグラフ"),
    ("lithograph", "リトグラフ"),
    ("Daguerreotype", "ダゲレオタイプ"),
    ("daguerreotype", "ダゲレオタイプ"),
    ("Heliograph", "ヘリオグラフ"),
    ("heliograph", "ヘリオグラフ"),
    ("Kaleidoscope", "カレイドスコープ"),
    ("kaleidoscope", "カレイドスコープ"),
    ("Chronometer", "クロノメーター"),
    ("chronometer", "クロノメーター"),
    ("Astrolabe", "アストロラーベ"),
    ("astrolabe", "アストロラーベ"),
    ("Monochrome", "モノクローム"),
    ("monochrome", "モノクローム"),
    ("Silhouettes", "シルエット"),
    ("Equinox", "イクイノックス"),
    ("Solstice", "ソルスティス"),
    ("Clara found us by the quiet fountain", "クララは静かな噴水のそばで僕らを見つけた"),
    ("Elena walked slowly along the stone pier", "エレナは石造りの桟橋をゆっくり歩いた"),
    ("Marco waited beneath the clock tower", "マルコは時計塔の下で待っていた"),
    ("Nadia wrote a note on the torn map", "ナディアは破れた地図にメモを書いた"),
    ("Julian sang softly into the warm breeze", "ジュリアンは温かな風に向かってそっと歌った"),
    ("Tessa lifted the brass lantern high", "テッサは真鍮のランタンを高く掲げた"),
    ("Dante followed the footprints in the snow", "ダンテは雪の中の足跡を辿った"),
    ("Through a kaleidoscope of cobalt light", "コバルト色の光のカレイドスコープを通して"),
    ("The chronometer ticks beside my pillow", "枕元でクロノメーターが時を刻んでいる"),
    ("An old lithograph hangs above the desk", "机の上に古いリトグラフが掛かっている"),
    ("Fading like a sepia daguerreotype", "セピア色のダゲレオタイプのように色褪せて"),
]

# 7. Anti-Collapse Repetitive Choruses & Anti-Stutter Short Phrases
ANTI_COLLAPSE_BLOCKS: list[list[tuple[str, str]]] = [
    [
        ("Me, I'm restless, restless now", "僕は落ち着かない、今も落ち着かない"),
        ("Me, I'm restless, and you know why", "僕は落ち着かない、君はその理由を知っている"),
        ("Me, I'm restless, restless, restless now", "僕は落ち着かない、落ち着かない、今も落ち着かない"),
        ("Holding steady is the best I can do", "踏ん張り続けるのが僕にできる最善のこと"),
        ("You don't know how restless we are", "僕らがどれほど落ち着かないか君は知らない"),
        ("Restless", "落ち着かない"),
        ("Always", "いつも"),
        ("Restless", "落ち着かない"),
    ],
    [
        ("High above", "遥か高く"),
        ("Far beyond the clouds", "雲の遥か彼方へ"),
        ("Take a ride on this silver train fueled by hope", "希望を燃料にしたこの銀色の列車に乗って"),
        ("Spread your wings and watch the open sky", "翼を広げて開けた空を見上げて"),
        ("We can fly", "僕らは飛べる"),
        ("Touch the wind", "風に触れて"),
        ("You and I", "君と僕"),
        ("High above", "遥か高く"),
    ],
    [
        ("Stay with me", "そばにいて"),
        ("Stay with me", "そばにいて"),
        ("Don't turn away", "目を背けないで"),
        ("Don't turn away", "目を背けないで"),
        ("Hold on fast", "しっかり掴まって"),
        ("Hold on fast", "しっかり掴まって"),
        ("Through the night", "この夜を越えて"),
        ("Through the night", "この夜を越えて"),
    ],
    [
        ("Me, I'm fearless, fearless here", "私は恐れない、ここでは恐れない"),
        ("Me, I'm fearless, and you see it too", "私は恐れない、あなたにもそれが分かっている"),
        ("Me, I'm fearless, fearless, fearless here", "私は恐れない、恐れない、ここでは恐れない"),
        ("Walking forward is the best I can do", "前へ進むことが私にできる最善のこと"),
        ("You don't know how fearless we are", "私たちがどれほど恐れないかあなたは知らない"),
        ("Fearless", "恐れない"),
        ("Standing", "立ち続ける"),
        ("Fearless", "恐れない"),
    ],
]

# 8. Natural Idioms & Multi-Clause Faithfulness
IDIOM_MULTICLAUSE_LINES: list[tuple[str, str]] = [
    ("Don't cry wolf when the night is calm", "穏やかな夜に嘘の警報を鳴らすな"),
    ("Stop crying wolf before nobody listens", "誰も耳を貸さなくなる前に嘘の騒ぎをやめろ"),
    ("I searched high and low across the harbor", "港じゅうをあちこち探し回った"),
    ("We're hunting high and low for the missing key", "なくした鍵をあちこち探し回っている"),
    ("Now I must wave goodbye from the pier", "今は桟橋から手を振って別れを告げなければならない"),
    ("Wave goodbye as the ferry pulls away", "フェリーが離れていく中、手を振ってさよならを"),
    ("I'm losing my mind waiting for your reply", "君の返事を待ちながら気が狂いそうだ"),
    ("Let me catch my breath before we run again", "また走り出す前に息を整えさせて"),
    ("You always take my kindness for granted", "君はいつも僕の優しさを当たり前だと思っている"),
    ("Out of the blue, the autumn rain began", "まったく突然に、秋の雨が降り出した"),
    ("Read between the lines of the letter I sent", "僕が送った手紙の行間を読んでくれ"),
    ("Even when I hit rock bottom, I rise again", "どん底に落ちても、僕はまた立ち上がる"),
    ("Don't turn a blind eye to the tears I shed", "僕が流した涙から目を背けないで"),
    ("We burned our bridges and never looked back", "僕らは退路を断って二度と振り返らなかった"),
    ("Even though the winter wind bites hard, I keep walking home", "冬の風が激しく吹きつけても、僕は家へ歩き続ける"),
    ("Before the last train leaves the station, tell me what you feel", "終電が駅を出る前に、君の気持ちを教えてくれ"),
    ("As long as the candles burn on the table, we are not afraid", "テーブルのろうそくが灯る限り、僕らは恐れない"),
    ("While the city sleeps beneath the fog, we drive along the coast", "街が霧の下で眠るあいだ、僕らは海辺を車で走る"),
    ("Until the broken clock starts ticking again, I will guard this room", "壊れた時計がまた動き出すまで、僕はこの部屋を守る"),
    ("Although my hands are trembling now, I won't drop the key", "いま僕の手は震えているけれど、この鍵は落とさない"),
    ("Because we never spoke the truth, the silence grew too loud", "僕らが真実を語らなかったせいで、沈黙はあまりにも大きくなった"),
    ("Unless we open every shutter, the sunlight cannot reach the floor", "すべての雨戸を開けない限り、陽の光は床に届かない"),
    ("Whether the sky turns clear or gray, I'll meet you on the bridge", "空が晴れても曇っても、あの橋の上で君に会うよ"),
    ("After the applause fades into silence, only the echo remains", "拍手が静寂に消えたあと、残るのはただ残響だけ"),
]


def _apply_case(text: str, mode: str) -> str:
    if mode == "lower":
        return text.lower()
    if mode == "upper":
        return text.upper()
    if mode == "sentence":
        return (text[0].upper() + text[1:].lower()) if len(text) > 1 else text.upper()
    return text


def generate_songs(seed: int = 5301) -> list[dict]:
    rng = random.Random(seed)
    songs: list[dict] = []
    sid = 8300001

    # Track 1: Polarity & Negation contrastive (100 songs, 24 lines)
    for i in range(100):
        chosen = rng.sample(POLARITY_PAIRS, 12)
        mode = ["orig", "lower", "orig", "sentence", "upper"][i % 5]
        src, tgt = [], []
        for pos_pair, neg_pair in chosen:
            order = (pos_pair, neg_pair) if rng.random() < 0.5 else (neg_pair, pos_pair)
            for en, ja in order:
                src.append(_apply_case(en, mode))
                tgt.append(ja)
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # Track 2: Time units, Numbers & Countdowns (60 songs, 24 lines)
    for i in range(60):
        chosen = rng.sample(TIME_NUM_LINES, 24)
        mode = ["orig", "lower", "sentence", "upper", "orig"][i % 5]
        src = [_apply_case(en, mode) for en, _ in chosen]
        tgt = [ja for _, ja in chosen]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # Track 3: Colors & Mineral shades (55 songs, 24 lines)
    for i in range(55):
        chosen = rng.sample(COLOR_MINERAL_LINES, 24)
        mode = ["orig", "lower", "sentence", "orig"][i % 4]
        src = [_apply_case(en, mode) for en, _ in chosen]
        tgt = [ja for _, ja in chosen]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # Track 4: Omission & Truncation prevention (65 songs, 24 lines)
    for i in range(65):
        chosen = rng.sample(OMISSION_COMPLETION_LINES, 24)
        mode = ["orig", "lower", "sentence", "orig"][i % 4]
        src = [_apply_case(en, mode) for en, _ in chosen]
        tgt = [ja for _, ja in chosen]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # Track 5: Voice, Inversion, Negative Imperatives & Cooperative Verbs (70 songs, 24 lines)
    for i in range(70):
        chosen = rng.sample(VOICE_ROLE_PAIRS, 12)
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        src, tgt = [], []
        for p1, p2 in chosen:
            order = (p1, p2) if rng.random() < 0.5 else (p2, p1)
            for en, ja in order:
                src.append(_apply_case(en, mode))
                tgt.append(ja)
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # Track 6: OOV Proper Nouns & Loanwords (40 songs, 24 lines)
    for i in range(40):
        chosen = rng.sample(OOV_LOANWORD_LINES, 24)
        mode = ["orig", "lower", "orig", "upper"][i % 4]
        src = [_apply_case(en, mode) for en, _ in chosen]
        tgt = [ja for _, ja in chosen]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # Track 7: Anti-Collapse & Anti-Stutter Mixed Songs (30 songs, 24 lines)
    for i in range(30):
        b1 = ANTI_COLLAPSE_BLOCKS[i % len(ANTI_COLLAPSE_BLOCKS)]
        b2 = ANTI_COLLAPSE_BLOCKS[(i + 1) % len(ANTI_COLLAPSE_BLOCKS)]
        om = rng.sample(OMISSION_COMPLETION_LINES, 8)
        block = b1 + om + b2
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        src = [_apply_case(en, mode) for en, _ in block]
        tgt = [ja for _, ja in block]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # Track 8: Natural Idioms & Multi-Clause Faithfulness (30 songs, 24 lines)
    for i in range(30):
        chosen = rng.sample(IDIOM_MULTICLAUSE_LINES, 24)
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        src = [_apply_case(en, mode) for en, _ in chosen]
        tgt = [ja for _, ja in chosen]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    return songs


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    jsonl_path = root / "data" / "v5" / "v5_3_hardfix.jsonl"
    out_bundle = root / "data" / "v5" / "bundles" / "v5_3_hardfix"
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    songs = generate_songs(seed=5301)
    with open(jsonl_path, "w", encoding="utf-8") as f:
        for s in songs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")

    summary = build_v5_bundle(
        ja_tok_path=root / "data" / "v5" / "ja_tok_32k" / "tokenizer.json",
        en_tok_path=root / "data" / "v5" / "en_tok" / "tokenizer.json",
        out_dir=out_bundle,
        songs_jsonl=[str(jsonl_path)],
    )
    print(json.dumps({"jsonl": str(jsonl_path), "songs": len(songs), "bundle": summary}, indent=2))


if __name__ == "__main__":
    main()
