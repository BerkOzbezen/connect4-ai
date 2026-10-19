# En ogretici hatalar: minimax6

## 1. asama=opening hata_turu=draw_to_loss hamle_sayisi=10

```
. . . . . . .
. . . X . . .
. . . O . . .
. . . X . . .
. . . O . . .
. O O X X X O
```

- moves: `3333364152`
- solver skorlari (sutun 0-6): `[-14, -14, 0, -14, -2, -2, -3]`
- ajanin secimi: sutun 5 (skor=-2)
- en iyi hamle(ler): [2] (skor=0)

## 2. asama=opening hata_turu=win_to_loss hamle_sayisi=10

```
. . . . . . .
. . . O . . .
. . . X . . .
. . . O . . .
. O . X . . .
. O X X O X .
```

- moves: `3154333321`
- solver skorlari (sutun 0-6): `[-10, -1, -4, -5, -4, 3, -5]`
- ajanin secimi: sutun 2 (skor=-4)
- en iyi hamle(ler): [5] (skor=3)

## 3. asama=opening hata_turu=win_to_draw hamle_sayisi=2

```
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . O X . . .
```

- moves: `32`
- solver skorlari (sutun 0-6): `[-3, -3, 0, 0, -2, 2, 1]`
- ajanin secimi: sutun 2 (skor=0)
- en iyi hamle(ler): [5] (skor=2)

## 4. asama=midgame hata_turu=win_to_loss hamle_sayisi=19

```
. . . . . . .
. . . X . . .
. . . O X . .
. X O O O . .
. X O X X . O
X O X O O X X
```

- moves: `2332630251144613344`
- solver skorlari (sutun 0-6): `[4, -3, -1, -1, -10, -1, -2]`
- ajanin secimi: sutun 2 (skor=-1)
- en iyi hamle(ler): [0] (skor=4)

## 5. asama=midgame hata_turu=draw_to_loss hamle_sayisi=16

```
. . . . . . .
. . . . . . .
. . . O X . .
. . . X O X O
. . . O X O O
O X . O X X X
```

- moves: `1343335560564446`
- solver skorlari (sutun 0-6): `[-2, -2, -2, 0, -2, -2, -12]`
- ajanin secimi: sutun 5 (skor=-2)
- en iyi hamle(ler): [3] (skor=0)

## 6. asama=midgame hata_turu=win_to_draw hamle_sayisi=11

```
. . . . . . .
. . . . . X .
. . . . . X .
O . . . O O .
X . . . X X .
O . . . O X .
```

- moves: `54554450005`
- solver skorlari (sutun 0-6): `[1, 0, -6, 0, -3, 0, -3]`
- ajanin secimi: sutun 3 (skor=0)
- en iyi hamle(ler): [0] (skor=1)

## 7. asama=endgame hata_turu=win_to_loss hamle_sayisi=26

```
. O . X . . X
. X . X . . O
. O . X . . X
O O . O X . O
X X . X O O O
O X . O O X X
```

- moves: `63345336166630113504411160`
- solver skorlari (sutun 0-6): `[4, None, -7, None, -3, 1, None]`
- ajanin secimi: sutun 4 (skor=-3)
- en iyi hamle(ler): [0] (skor=4)

## 8. asama=endgame hata_turu=draw_to_loss hamle_sayisi=26

```
. O . X O . .
. X . X O . .
. X . O X . O
. O . X O . X
. X O O O X O
. O X X O X X
```

- moves: `31541334546143361466341122`
- solver skorlari (sutun 0-6): `[-2, None, -2, None, None, 0, 0]`
- ajanin secimi: sutun 2 (skor=-2)
- en iyi hamle(ler): [5, 6] (skor=0)
