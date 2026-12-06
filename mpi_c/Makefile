CC ?= gcc
MPICC ?= mpicc
CFLAGS ?= -O2 -Wall -Wextra -std=c11
LDFLAGS ?= -lm

all: pfilter seq_filter

pfilter: pfilter.c
	$(MPICC) $(CFLAGS) -o $@ $< $(LDFLAGS)

seq_filter: seq_filter.c
	$(CC) $(CFLAGS) -o $@ $< $(LDFLAGS)

clean:
	rm -f pfilter seq_filter results_c.csv

.PHONY: all clean
