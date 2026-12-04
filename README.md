# Mikroskop USB

Program do obsługi mikroskopu / kamery USB na Windows (zamiennik „Digital Viewer”).

- obrót o 90° i o dowolny kąt, odbicia lustrzane
- zoom cyfrowy kółkiem myszy, przesuwanie obrazu
- korekcja obrazu: jasność, kontrast, gamma, nasycenie, wyostrzanie, odszumianie, balans bieli
- pomiary (linijka, okrąg) w mm/µm po kalibracji, siatka, krzyż, podziałka
- wskaźnik ostrości, zamrażanie obrazu
- zdjęcia PNG/JPG i nagrywanie MP4 (H.264 przez ffmpeg)
- okno ustawień sterownika kamery (ekspozycja itd.)

## Uruchomienie

Wymaga Pythona 3.12+.

```bash
pip install -r requirements.txt
```

Potem dwuklik na `Mikroskop.pyw` albo `Uruchom Mikroskop.bat` (ten sam plik doinstaluje brakujące biblioteki). Skróty klawiszowe: `F1` w programie.
