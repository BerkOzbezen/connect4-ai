# En ogretici hatalar: az

## 1. asama=opening hata_turu=draw_to_loss hamle_sayisi=4

```
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
X O X . . . O
```

- moves: `0126`
- solver skorlari (sutun 0-6): `[0, -1, 0, 0, -1, 0, -2]`
- ajanin secimi: sutun 1 (skor=-1)
- en iyi hamle(ler): [0, 2, 3, 5] (skor=0)

## 2. asama=opening hata_turu=win_to_loss hamle_sayisi=2

```
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. . . . . . .
. X . . O . .
```

- moves: `14`
- solver skorlari (sutun 0-6): `[-4, -2, -1, 2, -1, -2, -2]`
- ajanin secimi: sutun 1 (skor=-2)
- en iyi hamle(ler): [3] (skor=2)

## 3. asama=opening hata_turu=win_to_draw hamle_sayisi=6

```
. . . . . . .
. . . . . . .
. . . O . . .
. . . X . . .
. . . O . . .
O . . X . . X
```

- moves: `336033`
- solver skorlari (sutun 0-6): `[0, -2, -2, 0, 0, -2, 2]`
- ajanin secimi: sutun 3 (skor=0)
- en iyi hamle(ler): [6] (skor=2)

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

## 5. asama=midgame hata_turu=draw_to_loss hamle_sayisi=12

```
. . . . . . .
. . . . . . .
. . . . . . .
. . O X . . .
. . X O O . .
X X O X X O O
```

- moves: `364224133205`
- solver skorlari (sutun 0-6): `[-2, -2, -1, -1, -1, 0, 0]`
- ajanin secimi: sutun 2 (skor=-1)
- en iyi hamle(ler): [5, 6] (skor=0)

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
- ajanin secimi: sutun 1 (skor=0)
- en iyi hamle(ler): [0] (skor=1)

## 7. asama=endgame hata_turu=draw_to_loss hamle_sayisi=27

```
. . . X . . .
O O . O . X .
X X . X . O .
O X . O O X .
X O O O X X .
O X X X O O X
```

- moves: `603315510314333000552211445`
- solver skorlari (sutun 0-6): `[-4, -4, -7, None, 0, 0, -4]`
- ajanin secimi: sutun 0 (skor=-4)
- en iyi hamle(ler): [4, 5] (skor=0)

## 8. asama=endgame hata_turu=win_to_draw hamle_sayisi=26

```
. . . X X . .
. . . X O . .
. X . O O X .
O O . X O O .
O X X O X O .
X X O O O X X
```

- moves: `12140113533344243440356550`
- solver skorlari (sutun 0-6): `[0, 2, 0, None, None, 0, 0]`
- ajanin secimi: sutun 0 (skor=0)
- en iyi hamle(ler): [1] (skor=2)
