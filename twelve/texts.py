# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""A short native passage (about 12-15 s) in each of the 31 languages MOSS-TTS Local v1.5 supports, used by
`twelve invent --language X` so a new voice is invented while speaking that language (a voice invented in English
and cloned into another language keeps an English accent: docs/VOICE_CREATION.md). Same scene in every language:
a quiet harbour, a radio, someone listening."""

INVENT_TEXTS = {
    "English": "The harbour was quiet that morning. A few boats rocked against the pier, and somewhere a radio was "
               "playing an old song. I stood there for a while, just listening, before I walked on.",
    "Chinese": "那天早上，港口很安静。几条小船靠着码头轻轻摇晃，不知从哪里传来收音机播放的一首老歌。我在那里站了一会儿，静静地听着，然后继续往前走。",
    "Cantonese": "嗰日朝早，海港好靜。幾隻小船喺碼頭邊輕輕咁搖，唔知邊度有部收音機播緊一首老歌。我企喺度聽咗一陣，先至繼續行。",
    "Arabic": "كان الميناء هادئًا في ذلك الصباح. كانت بعض القوارب تتمايل بجانب الرصيف، وفي مكان ما كان مذياع يعزف أغنية "
              "قديمة. وقفت هناك لبعض الوقت أستمع فقط، ثم تابعت طريقي.",
    "Czech": "Toho rána byl přístav tichý. Pár lodí se pohupovalo u mola a odněkud hrálo rádio starou píseň. Chvíli "
             "jsem tam stál a jen poslouchal, než jsem šel dál.",
    "Danish": "Havnen var stille den morgen. Et par både gyngede ved molen, og et sted spillede en radio en gammel "
              "sang. Jeg stod der et stykke tid og lyttede, før jeg gik videre.",
    "Dutch": "De haven was stil die ochtend. Een paar boten wiegden tegen de steiger, en ergens speelde een radio een "
             "oud liedje. Ik bleef er even staan, luisterde alleen maar, en liep toen verder.",
    "Finnish": "Satama oli hiljainen sinä aamuna. Muutama vene keinui laiturin vieressä, ja jossain radio soitti "
               "vanhaa laulua. Seisoin siinä hetken ja vain kuuntelin, ennen kuin jatkoin matkaa.",
    "French": "Le port était calme ce matin-là. Quelques bateaux se balançaient contre le quai, et quelque part une "
              "radio jouait une vieille chanson. Je suis resté là un moment, à écouter, avant de reprendre ma route.",
    "German": "Der Hafen war still an diesem Morgen. Ein paar Boote schaukelten am Steg, und irgendwo spielte ein "
              "Radio ein altes Lied. Ich blieb eine Weile stehen und hörte einfach zu, bevor ich weiterging.",
    "Greek": "Το λιμάνι ήταν ήσυχο εκείνο το πρωί. Μερικές βάρκες λικνίζονταν δίπλα στην προβλήτα, και κάπου ένα "
             "ραδιόφωνο έπαιζε ένα παλιό τραγούδι. Στάθηκα εκεί για λίγο, απλώς ακούγοντας, πριν συνεχίσω τον δρόμο μου.",
    "Hebrew": "הנמל היה שקט באותו בוקר. כמה סירות התנדנדו ליד המזח, ואיפשהו רדיו ניגן שיר ישן. עמדתי שם זמן מה, "
              "רק הקשבתי, ואז המשכתי ללכת.",
    "Hindi": "उस सुबह बंदरगाह शांत था। कुछ नावें घाट के पास धीरे-धीरे हिल रही थीं, और कहीं एक रेडियो पर पुराना गाना बज "
             "रहा था। मैं कुछ देर वहीं खड़ा सुनता रहा, फिर आगे बढ़ गया।",
    "Hungarian": "A kikötő csendes volt aznap reggel. Néhány csónak ringatózott a móló mellett, és valahol egy rádió "
                 "egy régi dalt játszott. Egy darabig ott álltam és csak hallgattam, mielőtt továbbmentem.",
    "Italian": "Quella mattina il porto era tranquillo. Alcune barche dondolavano contro il molo, e da qualche parte "
               "una radio suonava una vecchia canzone. Rimasi lì per un po', ad ascoltare, prima di proseguire.",
    "Japanese": "その朝、港は静かだった。何艘かの小舟が桟橋のそばで揺れていて、どこかでラジオが古い歌を流していた。私はしばらくそこに立って、ただ耳を傾けてから、また歩き出した。",
    "Korean": "그날 아침 항구는 조용했다. 배 몇 척이 부두 옆에서 흔들리고 있었고, 어디선가 라디오에서 옛 노래가 "
              "흘러나왔다. 나는 잠시 그곳에 서서 그냥 듣고 있다가 다시 걸어갔다.",
    "Macedonian": "Пристаништето беше мирно тоа утро. Неколку чамци се нишаа покрај кејот, а некаде радио пушташе "
                  "стара песна. Стоев таму некое време, само слушав, а потоа продолжив понатаму.",
    "Malay": "Pelabuhan itu sunyi pada pagi itu. Beberapa buah bot terumbang-ambing di tepi jeti, dan entah di mana "
             "sebuah radio sedang memainkan lagu lama. Saya berdiri di situ seketika, hanya mendengar, sebelum "
             "meneruskan perjalanan.",
    "Persian": "آن روز صبح بندر آرام بود. چند قایق کنار اسکله تکان می‌خوردند و جایی رادیویی آهنگی قدیمی پخش می‌کرد. "
               "مدتی همان‌جا ایستادم و فقط گوش دادم، بعد به راهم ادامه دادم.",
    "Polish": "Tego ranka port był cichy. Kilka łodzi kołysało się przy pomoście, a gdzieś radio grało starą "
              "piosenkę. Stałem tam przez chwilę, tylko słuchając, zanim ruszyłem dalej.",
    "Portuguese": "O porto estava calmo naquela manhã. Alguns barcos balançavam junto ao cais, e em algum lugar um "
                  "rádio tocava uma canção antiga. Fiquei ali por um tempo, só ouvindo, antes de seguir em frente.",
    "Romanian": "Portul era liniștit în dimineața aceea. Câteva bărci se legănau lângă debarcader, iar undeva un "
                "radio cânta o melodie veche. Am stat acolo o vreme, doar ascultând, înainte să merg mai departe.",
    "Russian": "В то утро в гавани было тихо. Несколько лодок покачивались у причала, а где-то радио играло старую "
               "песню. Я постоял там немного, просто слушая, а потом пошёл дальше.",
    "Spanish": "El puerto estaba tranquilo esa mañana. Algunos barcos se mecían junto al muelle, y en algún lugar "
               "una radio tocaba una canción antigua. Me quedé allí un rato, solo escuchando, antes de seguir mi camino.",
    "Swahili": "Bandari ilikuwa kimya asubuhi ile. Mashua chache zilikuwa zikiyumba kando ya gati, na mahali fulani "
               "redio ilikuwa ikicheza wimbo wa zamani. Nilisimama pale kwa muda, nikisikiliza tu, kabla ya kuendelea "
               "na safari yangu.",
    "Swedish": "Hamnen var stilla den morgonen. Några båtar gungade vid bryggan, och någonstans spelade en radio en "
               "gammal sång. Jag stod där en stund och bara lyssnade, innan jag gick vidare.",
    "Tagalog": "Tahimik ang daungan nang umagang iyon. Ilang bangka ang umuugoy sa tabi ng pantalan, at sa kung saan "
               "ay may radyong tumutugtog ng lumang kanta. Tumayo ako roon nang ilang sandali, nakikinig lang, bago ako "
               "nagpatuloy sa paglalakad.",
    "Thai": "เช้าวันนั้นท่าเรือเงียบสงบ เรือสองสามลำโยกไปมาอยู่ข้างท่าเทียบเรือ และที่ไหนสักแห่งมีวิทยุกำลังเปิดเพลงเก่า "
            "ฉันยืนอยู่ตรงนั้นครู่หนึ่ง เพียงแค่ฟัง ก่อนจะเดินต่อไป",
    "Turkish": "O sabah liman sessizdi. Birkaç tekne iskelenin yanında sallanıyordu ve bir yerlerde bir radyo eski "
               "bir şarkı çalıyordu. Bir süre orada durup sadece dinledim, sonra yoluma devam ettim.",
    "Vietnamese": "Sáng hôm ấy bến cảng thật yên tĩnh. Vài chiếc thuyền khẽ đung đưa bên cầu tàu, và ở đâu đó một "
                  "chiếc radio đang phát một bài hát cũ. Tôi đứng đó một lúc, chỉ lắng nghe, rồi mới bước tiếp.",
}


def invent_text(language):
    """The native passage for `language` (case-insensitive); None for a language MOSS does not list."""
    lang = str(language or "English").strip().lower()
    for k, v in INVENT_TEXTS.items():
        if k.lower() == lang or (lang in ("mandarin",) and k == "Chinese") or (lang in ("farsi",) and k == "Persian") \
                or (lang in ("filipino",) and k == "Tagalog"):
            return v
    return None
