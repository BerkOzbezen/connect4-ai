// WebAssembly entry points for Pascal Pons' Connect 4 solver (AGPL v3), used
// unmodified from https://github.com/PascalPons/connect4. The opening book is
// handed over from JavaScript instead of being read from disk.
#include <cassert>
#include <cmath>
#include <vector>
#include <string>
#include <iostream>
#include <cstring>
#include "Solver.hpp"
using namespace GameSolver::Connect4;
static Solver *S; static int movesBuf[42], out[7];
extern "C" {
__attribute__((export_name("init"))) int init() { S = new Solver(); return 1; }
// returns the address for key bytes; values follow through book_values()
__attribute__((export_name("book_begin"))) void *book_begin(int keyBytes, int logSize) { S->book.T = S->book.initTranspositionTable(keyBytes, logSize); return S->book.T->getKeys(); }
__attribute__((export_name("book_values"))) void *book_values() { return S->book.T->getValues(); }
__attribute__((export_name("book_size"))) int book_size() { return (int)S->book.T->getSize(); }
__attribute__((export_name("book_end"))) void book_end(int depth) { S->book.depth = depth; }
__attribute__((export_name("moves_ptr"))) int *moves_ptr() { return movesBuf; }
__attribute__((export_name("out_ptr"))) int *out_ptr() { return out; }
__attribute__((export_name("analyze"))) void analyze(int n) {
  std::string s; for (int i = 0; i < n; i++) s += char('1' + movesBuf[i]);
  Position P; P.play(s); auto r = S->analyze(P); for (int i = 0; i < 7; i++) out[i] = r[i];
}
}
