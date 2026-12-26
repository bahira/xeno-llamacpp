CC      ?= gcc
ARCH    := $(shell uname -m)
SIMD    := $(if $(filter x86_64 amd64,$(ARCH)),-mbmi2,)
CFLAGS  ?= -O3 -march=native $(SIMD) -Wall -Wextra
LDLIBS  ?= -lm

test_xeno_types: test_xeno_types.c xeno_ggml_types.h xeno_q6q8.h
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

xeno_sidecar: xeno_sidecar.c
	$(CC) $(CFLAGS) $< -o $@ $(LDLIBS)

xeno_hkv_sidecar: xeno_hkv_sidecar.c
	$(CC) -O3 -std=c99 -Wall -Wextra -Werror -DNDEBUG -ffp-contract=off $< -o $@ $(LDLIBS)

.PHONY: run clean

run: test_xeno_types
	./test_xeno_types

clean:
	rm -f test_xeno_types test_xeno_types.exe xeno_sidecar xeno_sidecar.exe xeno_hkv_sidecar xeno_hkv_sidecar.exe
