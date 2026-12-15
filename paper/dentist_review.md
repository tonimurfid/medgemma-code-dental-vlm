# Tinjauan klinis: temuan pada radiograf panoramik

Terima kasih sudah membantu meninjau penelitian ini. Perkiraan isi: 10 pertanyaan. Jawaban singkat sudah cukup, dan "tidak yakin" juga jawaban yang berguna.

## Ringkasan penelitian

Kami melatih dua model AI yang menjawab dengan teks (MedGemma 1.5 dan MedGemma 2) dan satu model klasifikasi gambar biasa (ResNet-50). Tugasnya menyebutkan temuan apa saja yang terlihat pada satu radiograf panoramik. Model dilatih dengan 915 gambar dan diuji pada tiga dataset publik dari Bangladesh.

Yang dinilai hanya **ada atau tidaknya temuan pada satu gambar**, bukan gigi mana yang terkena.

## A. Definisi temuan

Label berasal dari kotak yang digambar pembuat dataset. Kalau ada minimal satu kotak untuk suatu temuan, gambar itu kami anggap positif. Kalau tidak ada kotak, kami anggap temuan itu tidak ada.

| Temuan (istilah di paper) | Kelas asli di dataset latih |
|---|---|
| Caries | Dental Caries |
| Missing tooth | Missing Tooth |
| Root canal treated tooth | Endodontically Treated Tooth |
| Impacted tooth | Impacted Third Molar (hanya molar ketiga) |
| Periapical lesion | Periapical Lesion |
| Retained root | Retained Root |
| Tooth fracture | Tooth Fracture |

**1.** Apakah ketujuh istilah Inggris ini sudah tepat secara klinis? Kalau belum, istilah apa yang sebaiknya dipakai?

**2.** Dari ketujuh temuan, mana yang menurut Anda tidak bisa dinilai dengan andal hanya dari radiograf panoramik?

**3.** Untuk "missing tooth", apakah gigi yang tidak tumbuh, sudah dicabut, atau molar ketiga yang tidak ada seharusnya dibedakan?

## B. Kelayakan label

**4.** Apakah wajar menganggap "tidak ada kotak" sebagai "temuan tidak ada"? Untuk temuan mana anggapan ini paling berisiko?

**5.** Kami menyamakan kelas berikut sebagai definisi yang sama di ketiga dataset. Apakah Anda setuju?

- Caries = Dental Caries
- Missing Teeth = Missing Tooth
- Root Canal dan Root Canal Treatment = Endodontically Treated Tooth

**6.** Kelas berikut kami anggap hanya mirip, jadi tidak masuk hasil utama. Apakah keputusan ini tepat?

- Broken Down Teeth dan BDR (kami baca sebagai "broken-down root") dengan Retained Root
- Apical Abscess dengan Periapical Lesion
- Horizontal dan Distoangular Impaction dengan Impacted Third Molar

## C. Apakah hasilnya masuk akal?

Angka di bawah adalah *balanced accuracy*, yaitu rata-rata sensitivitas dan spesifisitas. Nilai 0,50 setara dengan menebak dan 1,00 berarti sempurna. Rentang mencakup ketiga model; "data lain" adalah dua dataset di luar data latih.

| Temuan | Data sejenis data latih | Data lain |
|---|---|---|
| Root canal treated tooth | 0,91 sampai 0,93 | 0,52 sampai 0,85 |
| Missing tooth | 0,68 sampai 0,77 | 0,58 sampai 0,69 |
| Caries | 0,55 sampai 0,58 | 0,49 sampai 0,55 |
| Impacted tooth | 0,67 sampai 0,76 | tidak diuji |
| Retained root | 0,62 sampai 0,81 | tidak diuji |
| Periapical lesion | 0,52 sampai 0,66 (hanya 12 gambar positif) | tidak diuji |
| Tooth fracture | 0,50 sampai 0,63 (hanya 7 gambar positif) | tidak diuji |

Angka terendah 0,52 pada perawatan saluran akar berasal dari ResNet-50 yang menandai hampir semua gambar sebagai positif di satu dataset. Penyebab utamanya ambang keputusan yang tidak cocok untuk dataset itu.

**7.** Apakah urutan ini sesuai dengan pengalaman klinis Anda, yaitu perawatan saluran akar paling mudah dan karies paling sulit? Apa kemungkinan penjelasan klinisnya?

**8.** Di draf, kami menulis bahwa karies sulit karena radiograf panoramik memang kurang akurat dibanding bitewing untuk karies antargigi. Apakah penjelasan ini cukup, atau ada faktor klinis lain yang perlu disebut?

**9.** Untuk setiap temuan, mana yang lebih merugikan pasien: temuan terlewat atau alarm palsu?

**10.** Adakah kalimat di bagian Pembahasan yang menurut Anda berlebihan atau keliru secara klinis?

## D. Anda sebagai penulis

Anda direncanakan menjadi penulis kedua. Menurut pedoman ICMJE, setiap penulis harus memenuhi **keempat** syarat ini:

1. Berkontribusi nyata, misalnya memeriksa definisi klinis dan menafsirkan hasil.
2. Ikut menulis naskah atau merevisi isi pentingnya.
3. Menyetujui versi akhir sebelum dikirim.
4. Bersedia bertanggung jawab atas isi penelitian.

Menjawab pertanyaan di atas saja belum memenuhi semua syarat. Mohon baca juga naskah lengkapnya dan beri revisi. Naskah dan kodenya disusun dengan bantuan AI, jadi pemeriksaan Anda sangat penting.

Mohon isi:

- Nama lengkap dan gelar:
- Spesialisasi dan lama pengalaman membaca radiograf panoramik:
- Institusi, kota, negara:
- Email dan ORCID (kalau ada):
- Sumber dana atau konflik kepentingan (tulis "tidak ada" kalau memang tidak ada):
- Bersedia menjadi penulis sesuai keempat syarat di atas (ya/tidak):
- Bersedia naskah diunggah sebagai preprint sebelum dikirim ke jurnal (ya/tidak):
