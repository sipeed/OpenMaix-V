# On MaixStation:       make SDK=/path/to/device/runtime   (links via thin board_runtime.cpp adapter to device runtime)
# On a PC for the board: the same with CROSS=/path/to/bin/aarch64-none-linux-gnu-
# On a PC for the PC:   make pc            pc/run_op, pc/gen, pc/npu_serve; no board runtime needed, start stand_in.py first
# SDK points to the device's built-in runtime headers and shared libraries (not bundled in this repository).
CXX = $(CROSS)g++
FLAGS = -O2 -std=c++17 -Wall
LIBS = -L$(SDK)/lib -Wl,-rpath,/opt/lib -Wl,-rpath-link,$(SDK)/lib -lax_engine -lax_interpreter -lax_sys -lpthread -ldl
all: run_op gen npu_serve check_once
pc: pc/run_op pc/gen pc/npu_serve pc/check_once
%: %.cpp npu.h board_runtime.cpp pc/include/maix_engine_api.h pc/include/maix_sys_api.h
	$(CXX) $(FLAGS) -Ipc/include -I$(SDK)/include $< board_runtime.cpp -o $@ $(LIBS)
pc/%: %.cpp npu.h pc/engine.cpp pc/include/maix_engine_api.h pc/include/maix_sys_api.h
	g++ $(FLAGS) -Ipc/include $< pc/engine.cpp -o $@ -lpthread
clean:
	rm -f run_op gen npu_serve check_once pc/run_op pc/gen pc/npu_serve pc/check_once
.PHONY: all pc clean
