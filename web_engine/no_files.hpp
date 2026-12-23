// The browser build has no file system: minimal stand-ins so the solver's own
// (unused here) load/save functions compile. solver_wasm.cpp fills the book.
#pragma once
#include <iostream>
#include <string>
#include <fstream>
struct NoFile {
  NoFile(const std::string &, std::ios::openmode) {}
  bool fail() const { return true; }
  void read(char *, size_t) {} void write(const char *, size_t) {} void close() {}
};
namespace std { using NoFileIn = ::NoFile; }
#define ifstream NoFileIn
#define ofstream NoFileIn
