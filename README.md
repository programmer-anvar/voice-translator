# Jonli tarjimon - 1-bosqich

Bu dastur Windows kompyuterida ishlayotgan Zoom, Google Meet, Telegram yoki boshqa
dastur ovozini ushlaydi. GAP tugagach, nutqni matnga aylantiradi va tanlangan tilda
tarjima qilib oynada ko‘rsatadi.

## Bu versiyada nima bor

- WASAPI loopback orqali kompyuter ovozini ushlash
- Qurilmaning asl namuna olish tezligida ovozni qabul qilib, Whisper uchun 16 kHz ga o‘tkazish
- Gapni jimlikdan ajratish, uzun nutqni har ~4-7 soniyada bo‘lib tarjima qilish
- Tarjima paytida ham ovozni yo‘qotmasdan eshitish
- Oxirgi 50 ta gapni oynada ko‘rsatish (faqat xotirada, diskka yozilmaydi)
- Nutqni matnga aylantirish
- O'zbek, ingliz va rus tili orasida tarjima
- Oynani doim boshqa oynalar ustida ko‘rsatish
- Shaffof fon
- Eshitilgan ovoz yoki matnni diskka yozmaydigan ish tartibi
- Xato va internet muammolarini tushunarli ko‘rsatish

## Birinchi ishga tushirish

1. `start.bat` faylini ikki marta bosing.
2. Dastur modeli yuklayotganida 1-3 daqiqa kuting.
3. Manba va tarjima tilini tanlang.
4. “Ovoz” ro‘yxatidan kerakli `[Loopback]` qurilmani tanlang.
5. “Boshlash” tugmasini bosing.
6. Hech narsa eshitilmasa yoki Jimlik xabari chiqsa, bu normal: ovoz yo‘qligini bildiradi.

## Aqlli ishlashi uchun `.env`

Loyiha papkasidagi `.env` fayli sozlamalar uchun. Bu faylda API kalit
yo‘q; u faqat tarjimonning ishchi tilini va whisper modelini tanlaydi.

```text
SOURCE_LANGUAGE=English
TARGET_LANGUAGE=O'zbekcha
WHISPER_MODEL=small
WHISPER_DEVICE=cpu
WHISPER_COMPUTE_TYPE=int8
```

`WHISPER_MODEL` uchun `tiny`, `base`, `small`, `medium` yoki `large-v3`
tanlanadi. Kichik model tezroq, katta model aniqligi yuqoriroq, lekin
kompyuterni ko‘proq yuklaydi.

## Muhim eslatmalar

- Birinchi marta Silero va Whisper modellari internetdan yuklanadi.
- “Ovoz” ro‘yxatida `[Loopback]` yozuvi bo‘lmasa, Windows sozlamalaridan
  o‘zingiz hozir eshitayotgan qurilmani standart chiqish qilib qo‘ying.
- Dastur model yuklanmagan holatda 1-bosqich ish boshlanmasligi mumkin:
  internet yoki antivirus to‘siqini tekshiring.
- Tarjima avval Google orqali qilinadi. Google so‘rovni rad etsa, dastur 10 daqiqaga
  kompyuterdagi oflayn NLLB modeliga o‘tadi (birinchi marta ~620 MB yuklanadi).
  NLLB litsenziyasi (CC-BY-NC) tijoriy foydalanishga ruxsat bermaydi.
- Bu versiyada ovoz diskka yoki matn fayliga saqlanmaydi.
- 2-bosqichda ovoz chiqarish va mikrofon tarjimasi shu loyihaga qo‘shiladi.
# voice-translator
