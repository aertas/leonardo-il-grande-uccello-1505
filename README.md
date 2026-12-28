# Leonardo da Vinci — *Il Grande Uccello* (1505) · 3D & Flight Physics Open Source Lab

**TR:** *"Leonardo'nun Büyük Kuşu Neden 2 Saniyede Kırıldı?"* (Yörüngemdekiler / `@aertas`) bölümünün açık kaynak 3D inşa scriptleri, deterministik 3-DOF RK4 uçuş fiziği motoru, tarayıcı simülatörü ve doğrulanmış 1505 kodeks PDF kaynak paketi.

**EN:** Open-source Blender 4.5 Python build scripts, Sculta CAD parts, deterministic 3-DOF RK4 flight physics simulator (Three.js), verification benchmarks, and verified Public Domain 1505 codex PDF archives for the AERTAS video *"Why Leonardo's 1505 Great Bird Snapped in 2 Seconds"*.

- **Canlı Web Simülatörü / Live Simulator:** https://aertas.com/experiments/1505/
- **Seyir Defteri Yazısı / Companion Essay:** https://aertas.com/seyir/il-grande-uccello/
- **1505 Kodeks PDF Kaynak Paketi / Codex Archive:** [CODEX-1505-SOURCES.md](CODEX-1505-SOURCES.md)
- **Doğrulama & Lisans Kütüğü / Provenance:** [PROVENANCE.md](PROVENANCE.md)

---

## Klasör Yapısı / Repository Layout

```text
.
├── README.md                 # Proje rehberi ve çalıştırma adımları
├── CODEX-1505-SOURCES.md     # Doğrulanmış 1505 kodeks yazmaları & kamusal malı PDF bağlantıları
├── PROVENANCE.md             # Birincil arşiv, fizik metodolojisi, varlık ve lisans kütüğü
├── LICENSE                   # MIT Lisansı (AERTAS özgün kodları)
├── THIRD_PARTY_NOTICES.md    # Three.js (MIT), GNM v4 (Apache-2.0), Handcraft-3D (MIT), CC0 & Mixamo notları
├── blender-scripts/          # Blender 4.5 LTS Python inşa/montaj scriptleri & Sculta CAD dosyaları
├── simulator/                # aertas.com/experiments/1505/ tarayıcı simülatörü (3-DOF RK4 + Three.js r187)
└── data/
    └── results.json          # 4 zorunlu deney + 2002 kalibrasyon + 977 RK4 uç testi çıktısı
```

---

## 4 Fizik Deneyi Özeti (Monte Ceceri · `Δh = 200 m`, `dt = 1/120 s`)

| # | Konfigürasyon | Açıklık / Kütle | Süre & Menzil | Kök SF / `K_n` | Sonuç |
| :-: | :--- | :---: | :---: | :---: | :--- |
| 1 | **1487 Ornitopter (Kas Gücü)** | `10.5 m` · `136 kg` | `1.58 sn` · `7.8 m` | Güç açığı `12.8×` | Çakıldı |
| 2 | **1505 *Il Grande Uccello*** | `11.7 m` · `136 kg` | `2.56 sn` · `19.8 m` | `SF 0.65` · `K_n -0.04` | `1.67 sn`'de kök direk kırıldı |
| 2b | **1505 *Grande Nibbio* (`17.5 m`)** | `17.5 m` · `136 kg` | `4.85 sn` · `48.8 m` | `SF 0.37` · `K_n -0.04` | `0.38 sn`'de kırıldı |
| 3 | **1506 Zoroastro Efsanesi (Rüzgâr)** | `11.7 m` · `136 kg` | Kırılma `0.01 sn` | `SF 0.64` · `>50 km/s` | Direk dağıldı |
| 4 | **2026 Modern Karbon + Damla & Kuyruk** | `11.0 m` · `96 kg` | `205.3 sn` · `2.356 m` | `SF 3.04` · `K_n +0.25` | Dengeli süzülme |

---

## Yerelde Çalıştırma / Local Run

### 1. Fizik Doğrulama (Node.js 20+)
```bash
node simulator/verify-results.mjs
```

### 2. Tarayıcı Simülatörü (Yerel Statik Sunucu)
```bash
python3 -m http.server 8080 --directory simulator
# Aç / Open: http://localhost:8080/
# Sinema modu (HUD'suz): http://localhost:8080/?mode=cinema
```

### 3. Blender 4.5 LTS 3D İnşa Scriptleri
```bash
# Blender 4.5.18 LTS gerektirir; Kale Muhafızı FBX karakteri telif/lisans gereği repoda ham FBX olarak dağıtılmaz.
# Kendi Mixamo `castle_guard_01.fbx` dosyanızı `blender-scripts/sources/` altına koyarak çalıştırabilirsiniz:
bash blender-scripts/build_all.sh
```

---

## Zamansız Maliyet Ölçeği (`ADR-010` · Seçenek B)

Bu çalışmada döviz/enflasyondan bağımsız göreli değer ölçeği (`1× = 2026 Modern Uçan Karbon Replika`) kullanılır:
- **`1/400×`** — 120 cm 3D Yazıcı Maketi (Part 2): 2–3 nitelikli kahve parası (çeyrek makara filament).
- **`1×`** — Modern Uçan Karbon Replika (`~60` saat montaj): giriş seviyesi motosiklet / yeni yelkenkanat mertebesi.
- **`~5–6×`** — 1505 Sadık Müze Replikası (`300–600` saat el işçiliği): orta sınıf otomobil mertebesi *(üstelik uçmuyor)*.

---

## Lisans / License

- AERTAS tarafından yazılan Python, JavaScript, HTML, CSS, Sculta CAD ve doğrulama dosyaları **MIT Lisansı** altındadır (`LICENSE`).
- Üçüncü taraf kütüphane ve varlık bildirimleri için [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) ve [PROVENANCE.md](PROVENANCE.md) dosyalarına bakın.
