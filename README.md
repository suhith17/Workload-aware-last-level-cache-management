# Workload-aware-last-level-cache-management
implemented a configurable last-level cache simulator in C to evaluate different replacement policies. The simulator models a set-associative cache structure with parameterized size, associativity, and block size.


Usage:

Compile trace generator
gcc gen_trace.c -o gen_trace

Generate trace (500 is default, but can be changed to any chosen number of tokens) 
./gen_trace 500 > trace.txt 

Compile simulator 
gcc sim_v4.c -o sim_v4

Run Simulator
./sim_v4 trace.txt
