"""Generate a 100% original synthetic contrastive EN-JA lyric dataset & v5 bundle
targeting LyriDiff v5.1's top audit failure modes for v5.2 fine-tuning:
  1. Polarity & negation contrast (not/never/without/no longer/un-/antonyms)
  2. Voice, causative & subject-object role reversal
  3. Numbers, countdowns, colors & mixed-case vocabulary
  4. Natural lyric idioms (non-literal Japanese)
  5. Multi-clause faithfulness & repetitive short chorus anti-collapse

Usage:
  python scripts/build_v5_2_hardfix_bundle.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

from lyridiff.v5.build_bundles import build_v5_bundle

# 1. Polarity & Negation minimal pairs (positive, negative)
POLARITY_PAIRS: list[tuple[tuple[str, str], tuple[str, str]]] = [
    (("I can hear your voice in the dark", "暗闇の中で君の声が聞こえる"),
     ("I cannot hear your voice in the dark", "暗闇の中で君の声は聞こえない")),
    (("I will wait for you until dawn", "夜明けまで君を待っているよ"),
     ("I will not wait for you until dawn", "夜明けまで君を待ちはしない")),
    (("I remember the warmth of your hand", "君の手のぬくもりを覚えている"),
     ("I don't remember the warmth of your hand", "君の手のぬくもりは覚えていない")),
    (("You are still standing by my side", "君はまだ僕のそばに立っている"),
     ("You are no longer standing by my side", "君はもう僕のそばには立っていない")),
    (("We can cross this river tonight", "今夜この川を渡ることができる"),
     ("We can never cross this river tonight", "今夜この川を渡ることは決してできない")),
    (("She walked away with a quiet smile", "彼女は静かな微笑みを浮かべて去った"),
     ("She walked away without a single word", "彼女は一言も言わずに去っていった")),
    (("There is someone waiting at the door", "ドアの向こうで誰かが待っている"),
     ("There is nobody waiting at the door", "ドアの向こうで待っている人は誰もいない")),
    (("Everything we built is still alive", "僕らが築いたものはすべて生きている"),
     ("Nothing we built is left alive", "僕らが築いたものは何一つ残っていない")),
    (("The glass is broken on the floor", "ガラスが床の上で砕けている"),
     ("The glass remains unbroken on the floor", "ガラスは砕けずに床の上に残っている")),
    (("I am afraid of what tomorrow brings", "明日がもたらすものが怖い"),
     ("I am unafraid of what tomorrow brings", "明日がもたらすものを恐れてはいない")),
    (("We stay inside while the storm rolls by", "嵐が過ぎるあいだ僕らは中にいる"),
     ("We step outside while the storm rolls by", "嵐が過ぎるあいだ僕らは外へ踏み出す")),
    (("Look above the clouds for the silver moon", "雲の上に銀色の月を探して"),
     ("Look below the surface of the quiet sea", "静かな海の水面の下を見つめて")),
    (("I searched high and low for a sign", "手がかりを探してあちこち探し回った"),
     ("I stopped searching for a sign tonight", "今夜は手がかりを探すのをやめた")),
    (("He chose to stay and face the rain", "彼は残って雨に向き合うことを選んだ"),
    ("He refused to stay and face the rain", "彼は残って雨に向き合うことを拒んだ")),
    (("I need your permission to move on", "前へ進むのに君の許可がいる"),
     ("I don't need your permission to move on", "前へ進むのに君の許可はいらない")),
    (("The truth is hidden beneath the waves", "真実は波の下に隠されている"),
     ("The truth is floating on the water's surface", "真実は水面に浮かんでいる")),
    (("Neither the wind nor the rain could stop us", "風も雨も僕らを止めることはできなかった"),
     ("Both the wind and the rain were on our side", "風も雨も僕らの味方だった")),
    (("Don't ever let this fire die out", "この炎を決して消さないで"),
     ("Let this tired fire finally die out", "この疲れ果てた炎をようやく消してしまおう")),
    (("I wasn't ready to say goodbye", "さよならを言う準備はできていなかった"),
     ("I was finally ready to say goodbye", "ようやくさよならを言う準備ができた")),
    (("You never told me how it ends", "どんな結末になるか君は一度も教えてくれなかった"),
     ("You always told me how it ends", "どんな結末になるか君はいつも教えてくれた")),
    (("Without your light I lose my way", "君の光がなければ道に迷ってしまう"),
     ("With your light I find my way", "君の光があれば道を見つけられる")),
    (("This scar will not fade with time", "この傷跡は時が経っても消えない"),
     ("This scar will slowly fade with time", "この傷跡は時とともにゆっくり薄れていく")),
    (("I haven't forgotten the promise we made", "僕らが交わした約束を忘れてはいない"),
     ("I have forgotten the promise we made", "僕らが交わした約束を忘れてしまった")),
    (("No one can take this dream from me", "誰にもこの夢を僕から奪うことはできない"),
     ("Anyone could take this dream from me", "誰でもこの夢を僕から奪えてしまう")),
    (("It is not too late to turn around", "引き返すのにまだ遅すぎはしない"),
     ("It is far too late to turn around", "引き返すにはもう遅すぎる")),
    (("I won't pretend that nothing hurts", "何も痛まないふりなんてしない"),
     ("I still pretend that nothing hurts", "僕はまだ何も痛まないふりをしている")),
    (("We are not strangers anymore", "僕らはもう見知らぬ同士じゃない"),
     ("We have become strangers once again", "僕らはまた見知らぬ同士になってしまった")),
    (("Never look back at the burning bridge", "燃える橋を二度と振り返るな"),
     ("Always look back at where we began", "僕らが始まった場所をいつも振り返って")),
    (("Not a single star shines tonight", "今夜は星一つ輝いていない"),
     ("Every single star shines bright tonight", "今夜はすべての星が明るく輝いている")),
    (("The door is locked from the outside", "ドアは外側から鍵がかかっている"),
     ("The door is unlocked from the inside", "ドアは内側から鍵が開いている")),
    (("You don't have to carry it alone", "一人で抱え込む必要はないんだよ"),
     ("You have to carry it all alone", "君は一人でそれを抱え込まなければならない")),
    (("I couldn't breathe beneath the weight", "その重みの下で息ができなかった"),
     ("I could finally breathe again", "ようやくまた息ができるようになった")),
]

# 2. Voice, Causative & Subject-Object Role Contrast
VOICE_PAIRS: list[tuple[tuple[str, str], tuple[str, str]]] = [
    (("I hold you close through the cold night", "寒い夜の間じゅう君を強く抱きしめる"),
     ("I am held close through the cold night", "寒い夜の間じゅう強く抱きしめられている")),
    (("You left me standing in the pouring rain", "君は土砂降りの雨の中に僕を置き去りにした"),
     ("I left you standing in the pouring rain", "僕は土砂降りの雨の中に君を置き去りにした")),
    (("I watch you disappear into the crowd", "人混みへ消えていく君を見つめている"),
     ("You watch me disappear into the crowd", "人混みへ消えていく僕を君は見つめている")),
    (("The silence broke the fragile spell", "沈黙が脆い魔法を打ち砕いた"),
     ("The fragile spell was broken by silence", "脆い魔法は沈黙によって打ち砕かれた")),
    (("Don't make me beg for one more chance", "もう一度チャンスを乞わせないでくれ"),
     ("Don't let me throw away this chance", "このチャンスを僕に捨てさせないでくれ")),
    (("She made him wait until the train left", "彼女は列車が出るまで彼を待たせた"),
     ("He was made to wait until the train left", "彼は列車が出るまで待たされた")),
    (("You called my name across the empty hall", "がらんとしたホールの向こうから君が僕の名を呼んだ"),
     ("My name was called across the empty hall", "がらんとしたホールの向こうから僕の名が呼ばれた")),
    (("The tide pulled the wooden boat away", "潮の流れが木造の小舟を遠くへ引いていった"),
     ("The wooden boat was pulled away by the tide", "木造の小舟は潮の流れにさらわれた")),
    (("I forgave you before the sun went down", "日が沈む前に僕は君を許した"),
     ("You forgave me before the sun went down", "日が沈む前に君は僕を許してくれた")),
    (("Let the morning light wash over us", "朝の光に僕らを包み込ませよう"),
     ("We were washed away by the morning light", "僕らは朝の光に洗い流された")),
    (("They built this cage out of golden wire", "彼らは金の針金でこの檻を作った"),
     ("This cage was built out of golden wire", "この檻は金の針金で作られた")),
    (("You pushed me away when I needed you", "君を必要としていたのに君は僕を突き放した"),
     ("I was pushed away when I needed you", "君を必要としていたのに僕は突き放された")),
    (("Her laughter made the whole room shine", "彼女の笑い声が部屋中を明るく照らした"),
     ("The whole room was lit by her laughter", "部屋中が彼女の笑い声に照らされた")),
    (("I saved you from the rising flood", "押し寄せる洪水から僕は君を救った"),
     ("You saved me from the rising flood", "押し寄せる洪水から君は僕を救ってくれた")),
    (("The wind carried our paper lanterns high", "風が僕らの紙提灯を高く運んだ"),
     ("Our paper lanterns were carried by the wind", "僕らの紙提灯は風に運ばれていった")),
    (("Never let the fear control your heart", "恐れに心を支配させるな"),
     ("My heart is controlled by quiet fear", "僕の心は静かな恐れに支配されている")),
    (("I taught you how to read the stars", "星の読み方を僕は君に教えた"),
     ("You taught me how to read the stars", "星の読み方を君は僕に教えてくれた")),
    (("The storm tore the canvas roof apart", "嵐がキャンバスの屋根を引き裂いた"),
     ("The canvas roof was torn apart by the storm", "キャンバスの屋根は嵐に引き裂かれた")),
    (("He told me not to close my eyes", "目を閉じるなと彼は僕に言った"),
     ("I was told not to close my eyes", "目を閉じるなと僕は言われた")),
    (("You gave me wings to fly away", "飛び立つための翼を君は僕にくれた"),
     ("I was given wings to fly away", "飛び立つための翼を僕は与えられた")),
]

# 3. Numbers, Countdowns, Colors & Mixed-Case Vocabulary
NUM_COLOR_LINES: list[tuple[str, str]] = [
    ("three, two, one, jump into the sky", "3、2、1、空へ飛び込め"),
    ("Three, two, one, the curtain rises now", "3、2、1、いま幕が上がる"),
    ("one step forward, two steps back", "一歩前へ、二歩後ろへ"),
    ("ten seconds left until midnight strikes", "真夜中まであと10秒"),
    ("five minutes more before we say goodbye", "さよならを言うまであと5分"),
    ("a hundred reasons to stay right here", "ここに留まる100の理由"),
    ("a thousand miles between your town and mine", "君の街と僕の街を隔てる1000マイル"),
    ("a million stars scattered in the velvet sky", "ベルベットの空に散らばる100万の星"),
    ("zero doubt left in my beating chest", "高鳴る胸に迷いはゼロだ"),
    ("the first light touches the crimson horizon", "最初の光が深紅の地平線に触れる"),
    ("a second chance beneath the indigo rain", "藍色の雨の下での二度目のチャンス"),
    ("crimson petals falling on the silver street", "銀色の通りに舞い落ちる深紅の花びら"),
    ("scarlet ribbons tied around the old oak tree", "古い樫の木に結ばれた緋色のリボン"),
    ("emerald waves crashing on the ivory shore", "象牙色の岸辺に打ち寄せるエメラルドの波"),
    ("amber streetlights flicker in the quiet fog", "静かな霧の中で琥珀色の街灯がちらつく"),
    ("violet shadows stretch across the marble floor", "大理石の床にすみれ色の影が伸びる"),
    ("cobalt skies turning into charcoal gray", "コバルトの空がチャコールグレーに変わっていく"),
    ("golden dust dancing in the neon glow", "ネオンの光の中で踊る金色の塵"),
    ("obsidian night swallows the turquoise bay", "黒曜石の夜がターコイズの湾を飲み込む"),
    ("translucent wings shimmering in the morning mist", "朝霧の中で揺らめく半透明の翼"),
    ("seven days without a single phone call", "一度の電話もないまま7日間"),
    ("twenty-four hours spinning in a restless loop", "落ち着かないループの中を回る24時間"),
    ("count to three and open up your eyes", "3つ数えて目を開けて"),
    ("one last breath before the music fades", "音楽が消える前の最後の一息"),
    ("two shadows merging on the wet pavement", "濡れた舗道で重なり合う二つの影"),
    ("four seasons pass without a trace", "跡形もなく過ぎ去る四季"),
    ("twelve chimes echo from the clock tower", "時計塔から12回の鐘の音が響く"),
    ("half a lifetime spent chasing ghosts", "幻を追い続けて費やした半生"),
    ("eighteen summers written in a faded diary", "色褪せた日記に綴られた18回の夏"),
    ("ninety-nine percent sure we'll meet again", "また会えると99パーセント確信している"),
    ("ALL THE CRIMSON LIGHTS ARE FADING OUT", "深紅の光がすべて消えていく"),
    ("ONE MORE STEP INTO THE SILVER DAWN", "銀色の夜明けへもう一歩"),
]

# 4. Natural Lyric Idioms (non-literal)
IDIOM_LINES: list[tuple[str, str]] = [
    ("I'm losing my mind waiting for your reply", "君の返事を待ちながら気が狂いそうだ"),
    ("Let me catch my breath before we run again", "また走り出す前に息を整えさせて"),
    ("You always take my kindness for granted", "君はいつも僕の優しさを当たり前だと思っている"),
    ("She broke the ice with a crooked grin", "彼女はおどけた笑顔で場の空気を和らげた"),
    ("We're running out of time to fix this mess", "この混乱を直す時間はもう残っていない"),
    ("Out of the blue, the autumn rain began", "まったく突然に、秋の雨が降り出した"),
    ("Read between the lines of the letter I sent", "僕が送った手紙の行間を読んでくれ"),
    ("I wear my heart on my sleeve for you", "君の前では気持ちを隠さずさらけ出している"),
    ("Even when I hit rock bottom, I rise again", "どん底に落ちても、僕はまた立ち上がる"),
    ("Don't turn a blind eye to the tears I shed", "僕が流した涙から目を背けないで"),
    ("Hold your tongue if you have nothing kind to say", "優しい言葉がないなら黙っていてくれ"),
    ("We burned our bridges and never looked back", "僕らは退路を断って二度と振り返らなかった"),
    ("Call it a night and turn off the radio", "今夜はこれでおしまいにしてラジオを消そう"),
    ("I know I crossed the line this time", "今回ばかりは一線を越えたと分かっている"),
    ("Hold it together until the song is over", "曲が終わるまで気をしっかり持って"),
    ("Just let it slide and keep on walking", "そんなことは受け流して歩き続けよう"),
    ("At the end of the day, we're all alone", "結局のところ、僕らはみんな一人だ"),
    ("I know every corner of this town by heart", "この街の隅々までそらで覚えている"),
    ("Once in a blue moon, the clouds part cleanly", "ごくまれに、雲がきれいに晴れることがある"),
    ("That quiet lie was the last straw for me", "あの静かな嘘が僕にとって我慢の限界だった"),
    ("Words fail me when I look into your eyes", "君の瞳を見つめると言葉が出てこない"),
    ("Time flies when we dance under the bridge", "橋の下で踊っていると時はあっという間に過ぎる"),
    ("Everything is still up in the air tonight", "今夜はまだ何もかもが不確かなままだ"),
    ("I'm feeling under the weather since Monday", "月曜からずっと体調がすぐれない"),
    ("Sleep on it before you pack your bags", "荷物をまとめる前に一晩ゆっくり考えて"),
    ("It takes two to keep this rhythm alive", "このリズムを保つには二人の力が必要だ"),
    ("She's gone for good this cold November", "この寒い11月、彼女は二度と戻らない"),
    ("Keep your chin up through the heavy storm", "激しい嵐の中でも顔を上げていこう"),
    ("I'm head over heels for the sound of rain", "雨の音にすっかり夢中なんだ"),
    ("We're in the same boat drifting toward dawn", "僕らは夜明けへ漂う同じ船に乗っている"),
    ("Don't bite off more than you can chew", "抱えきれないほどの無理はしないで"),
    ("Peace of mind is all I ever asked for", "心の安らぎだけが僕の望んだすべてだった"),
]

# 5. Multi-Clause Faithfulness (both clauses translated cleanly)
MULTI_CLAUSE_LINES: list[tuple[str, str]] = [
    ("Even though the winter wind bites hard, I keep walking home", "冬の風が激しく吹きつけても、僕は家へ歩き続ける"),
    ("Before the last train leaves the station, tell me what you feel", "終電が駅を出る前に、君の気持ちを教えてくれ"),
    ("As long as the candles burn on the table, we are not afraid", "テーブルのろうそくが灯る限り、僕らは恐れない"),
    ("While the city sleeps beneath the fog, we drive along the coast", "街が霧の下で眠るあいだ、僕らは海辺を車で走る"),
    ("Until the broken clock starts ticking again, I will guard this room", "壊れた時計がまた動き出すまで、僕はこの部屋を守る"),
    ("When the thunder shakes the windowpane, pull the blanket higher", "雷が窓ガラスを揺らしたら、毛布をもっと引き上げて"),
    ("Not only did you steal my sleep, you rewrote every dream", "君は僕の眠りを奪っただけでなく、すべての夢を書き換えた"),
    ("Although my hands are trembling now, I won't drop the key", "いま僕の手は震えているけれど、この鍵は落とさない"),
    ("If you listen closely to the static, you'll hear an old melody", "ノイズに耳を澄ませば、古いメロディが聞こえるはずだ"),
    ("Because we never spoke the truth, the silence grew too loud", "僕らが真実を語らなかったせいで、沈黙はあまりにも大きくなった"),
    ("Wherever the winding road may lead, I'll carry your photograph", "曲がりくねった道がどこへ続いても、君の写真を持っていく"),
    ("Once the morning bell rings out, the night dissolves like smoke", "朝の鐘が鳴り響けば、夜は煙のように溶けて消える"),
    ("Unless we open every shutter, the sunlight cannot reach the floor", "すべての雨戸を開けない限り、陽の光は床に届かない"),
    ("Since the day you moved across the ocean, the seasons feel slower", "君が海の向こうへ引っ越した日から、季節がゆっくり感じられる"),
    ("Whether the sky turns clear or gray, I'll meet you on the bridge", "空が晴れても曇っても、あの橋の上で君に会うよ"),
    ("After the applause fades into silence, only the echo remains", "拍手が静寂に消えたあと、残るのはただ残響だけ"),
]

# 6. Repetitive Short Chorus Anti-Collapse Blocks
CHORUS_BLOCKS: list[list[tuple[str, str]]] = [
    [
        ("Stay with me", "そばにいて"),
        ("Stay with me", "そばにいて"),
        ("Don't walk away", "行かないで"),
        ("Don't walk away", "行かないで"),
        ("Hold on tight", "しっかりつかまって"),
        ("Hold on tight", "しっかりつかまって"),
        ("Through the night", "この夜を越えて"),
        ("Through the night", "この夜を越えて"),
    ],
    [
        ("Run away", "逃げ出そう"),
        ("Run away", "逃げ出そう"),
        ("Never stop", "立ち止まるな"),
        ("Never stop", "立ち止まるな"),
        ("Higher now", "もっと高く"),
        ("Higher now", "もっと高く"),
        ("Touch the sky", "空に触れて"),
        ("Touch the sky", "空に触れて"),
    ],
    [
        ("Come back home", "帰ってきて"),
        ("Come back home", "帰ってきて"),
        ("I'm still here", "僕はまだここにいる"),
        ("I'm still here", "僕はまだここにいる"),
        ("Call my name", "僕の名を呼んで"),
        ("Call my name", "僕の名を呼んで"),
        ("Loud and clear", "はっきりと大きく"),
        ("Loud and clear", "はっきりと大きく"),
    ],
    [
        ("No more tears", "もう涙はいらない"),
        ("No more tears", "もう涙はいらない"),
        ("No more fear", "もう恐れはいらない"),
        ("No more fear", "もう恐れはいらない"),
        ("Start again", "もう一度始めよう"),
        ("Start again", "もう一度始めよう"),
        ("Right here, right now", "いま、ここで"),
        ("Right here, right now", "いま、ここで"),
    ],
]


def _apply_case(text: str, mode: str) -> str:
    if mode == "lower":
        return text.lower()
    if mode == "upper":
        return text.upper()
    if mode == "sentence":
        return (text[0].upper() + text[1:].lower()) if len(text) > 1 else text.upper()
    return text


def generate_songs(seed: int = 2026) -> list[dict]:
    rng = random.Random(seed)
    songs: list[dict] = []
    sid = 8000001

    # A. Polarity contrastive songs (60 songs, 24 lines each = 12 minimal pairs per song)
    for i in range(60):
        chosen = rng.sample(POLARITY_PAIRS, 12)
        mode = ["orig", "lower", "orig", "sentence", "upper"][i % 5]
        src, tgt = [], []
        for pos_pair, neg_pair in chosen:
            if rng.random() < 0.5:
                order = (pos_pair, neg_pair)
            else:
                order = (neg_pair, pos_pair)
            for en, ja in order:
                src.append(_apply_case(en, mode))
                tgt.append(ja)
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # B. Voice & Role Reversal contrastive songs (35 songs, 24 lines each = 12 pairs)
    for i in range(35):
        chosen = rng.sample(VOICE_PAIRS, 12)
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        src, tgt = [], []
        for p1, p2 in chosen:
            order = (p1, p2) if rng.random() < 0.5 else (p2, p1)
            for en, ja in order:
                src.append(_apply_case(en, mode))
                tgt.append(ja)
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # C. Numbers, Countdowns & Colors mixed-case songs (25 songs, 24 lines each)
    for i in range(25):
        chosen = rng.sample(NUM_COLOR_LINES, 24)
        mode = ["lower", "orig", "sentence", "upper", "lower"][i % 5]
        src = [_apply_case(en, mode) for en, _ in chosen]
        tgt = [ja for _, ja in chosen]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # D. Natural Idioms songs (25 songs, 24 lines each)
    for i in range(25):
        chosen = rng.sample(IDIOM_LINES, 24)
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        src = [_apply_case(en, mode) for en, _ in chosen]
        tgt = [ja for _, ja in chosen]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    # E. Multi-Clause + Chorus Anti-Collapse songs (25 songs, 24 lines each)
    for i in range(25):
        mc = rng.sample(MULTI_CLAUSE_LINES, 8)
        chorus = CHORUS_BLOCKS[i % len(CHORUS_BLOCKS)]
        pol = rng.sample(POLARITY_PAIRS, 4)
        pol_flat = [pair for grp in pol for pair in grp]
        block = mc[:4] + chorus + mc[4:] + pol_flat[:4]
        mode = ["orig", "lower", "orig", "sentence"][i % 4]
        src = [_apply_case(en, mode) for en, _ in block]
        tgt = [ja for _, ja in block]
        songs.append({"id": sid, "src": src, "tgt": tgt})
        sid += 1

    return songs


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    jsonl_path = root / "data" / "v5" / "v5_2_hardfix.jsonl"
    out_bundle = root / "data" / "v5" / "bundles" / "v5_2_hardfix"
    jsonl_path.parent.mkdir(parents=True, exist_ok=True)

    songs = generate_songs(seed=2026)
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
