UNAME_S := $(shell uname -s)

CXX ?= g++
CXXFLAGS_BASE := -O3 -std=c++17 -fPIC -Wall -Wextra -Wno-unused-function

ifeq ($(UNAME_S),Darwin)
    TARGET := libendgame.dylib
    CXXFLAGS := $(CXXFLAGS_BASE)
    LDFLAGS := -dynamiclib
else
    TARGET := libendgame.so
    ARCH_FLAGS ?= -march=native
    CXXFLAGS := $(CXXFLAGS_BASE) $(ARCH_FLAGS)
    LDFLAGS := -shared
endif

.PHONY: all clean

all: $(TARGET)

$(TARGET): endgame.cpp
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $@ $<

clean:
	rm -f libendgame.so libendgame.dylib
