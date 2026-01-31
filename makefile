CC = g++
CFLAGS = -g -Wall -Wextra -Iinclude `pkg-config --cflags opencv4`
LDFLAGS = `pkg-config --libs opencv4`

BINS = build/stereo

all: $(BINS)

build/stereo: src/stereo.cpp src/helper.cpp
	mkdir -p build
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

clean:
	rm -rf build