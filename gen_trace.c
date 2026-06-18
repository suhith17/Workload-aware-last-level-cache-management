
#include <stdio.h>
#include <stdlib.h>

#define KV_BASE        0x10000UL  //starting point of KV memory
#define KV_STRIDE      0x40UL     //64 byte lines
#define KV_LIVE        100        //larger than the 64 cache slots that will be in the sim file
#define HOT_K          4          // first 4 tokens hot, next 8 warm
#define WARM_K         8

#define ACT_BASE       0xA0000UL //starting point of activation memory (filler)
#define ACT_STRIDE     0x40UL
#define ACT_LIVE       12

#define SEED           98765 //change this to change trace generation

static double randomizer(void) {
    return (double)rand() / (double)RAND_MAX;
}

int main(int argc, char **argv) {
    srand(SEED); 
    int tokens = 500; //how many tokens to generate
    if (argc >= 2) tokens = atoi(argv[1]); //can change tokens on command line

    int live = 0; //size of context window (init 0)

    for (int t = 0; t < tokens; t++) { //t = current token
        if (live < KV_LIVE) live++; //for every new token, history increases, stop at 100 (only has 100 token memory)

        
        for (int b = 0; b < live; b++) { //scans through all of the currently live historical tokens
            float att;
            if (b < HOT_K)               att = (float)(0.80 + randomizer()*0.20); //if b is 0-3, HOT
            else if (b < HOT_K + WARM_K) att = (float)(0.40 + randomizer()*0.20); //if b is 4-11 WARM
            else                         att = (float)(0.05 + randomizer()*0.15); //if b is 12+ COLD

            unsigned long addr = KV_BASE + (unsigned long)b * KV_STRIDE; //calculate exact address of b
            printf("R %lx %.4f\n", addr, att); //print R | addr | heat score 
        }

        {
            unsigned long addr = KV_BASE + (unsigned long)(live-1) * KV_STRIDE; //calulate address of new token
            printf("W %lx 0.9000\n", addr); //print W | addr | HOT
        }

        //this block is the "filler", it simulates how an LLM has to do a bunch of math 
        //in the background in addition to the other things it's doing. It calculates an
        //address, gives it a random middle of the pack heat score, and has an 80/20 chance
        //of being a read or write respectively. Loops 6 times
        for (int a = 0; a < 6; a++) { 
            int b = (int)(randomizer() * ACT_LIVE);
            float att = (float)(0.30 + randomizer() * 0.20);
            unsigned long addr = ACT_BASE + (unsigned long)b * ACT_STRIDE;
            printf("%c %lx %.4f\n", randomizer() < 0.2 ? 'W' : 'R', addr, att);
        }
    }
    fprintf(stderr, "Generated %d-token trace, %d live KV blocks\n", tokens, live);
    return 0;
}