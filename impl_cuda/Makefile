# SPDX-FileCopyrightText: Copyright (c) 2022-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

# CUDA_HOME and SMS are normally forwarded from ../Makefile.cuda (command-line
# assignments there override the defaults below). The defaults let this Makefile
# still build standalone via `make -C cuda`.
CUDA_HOME ?= /opt/cuda-12.3
CUDACC=$(CUDA_HOME)/bin/nvcc
SMS ?= 100
CUDA_ARCH = $(foreach SM,$(SMS),-gencode arch=compute_$(SM),code=sm_$(SM))
CUDACFLAGS= -c -O3 -Xcompiler -march=native  -lineinfo -Xptxas=-v $(CUDA_ARCH)

CC         = gcc
CFLAGS     = -O3 -march=native
PIC_CFLAGS = 

AR         = /usr/bin/ar 
RANLIB     = ranlib

ESLDIR         = easel
MYINCDIRS      = -I../../${ESLDIR} \
		 -I. \
		 -I..

OBJS = cu_slot.o numa_helpers.o oprofile.o utils.o cuFilter.o cuMSV.o cuBias.o cuVit.o cuFwd.o cuBck.o

all:   libcuhmm.a

libcuhmm.a: ${OBJS}
	${AR} -r ../libcuhmm.a $^ > /dev/null 2>&1
	@${RANLIB} ../libcuhmm.a
	@echo "impl_lib objects compiled:\c" > $@
	@date >> $@

oprofile.o: oprofile.cu
	${CC} -x c -I$(CUDA_HOME)/include ${CFLAGS} ${PIC_CFLAGS} ${MYINCDIRS} -o $@ -c $<

%.o: %.c
	${CC} ${CFLAGS} -I$(CUDA_HOME)/include ${PIC_CFLAGS} ${MYINCDIRS} -o $@ -c $<

%.o: %.cu
	${CUDACC} ${CUDACFLAGS} ${PIC_CFLAGS} ${MYINCDIRS} -o $@ -c $<

clean:
	-rm -f *.o *~ ../libcuhmm.a
