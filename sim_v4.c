#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define SETS   16
#define WAYS   4
#define LOG2_LINE  6   

#define WINDOW  128

#define W_REUSE    0.20f //weight scores
#define W_ATTN     0.50f   
#define W_RECENCY  0.30f

#define ATTN_HIT_BUMP    0.08f //weight increase for a hit 
#define ATTN_WRITE_BUMP  0.04f //weight increase for a write (slightly devalued)
#define ATTN_DECAY       0.004f  //slow decay of all weights over time 
#define ATTN_MAX         1.0f
#define ATTN_MIN         0.0f


typedef struct {
    int           valid;
    unsigned long tag;
    int           last_used;
    //for LLM-aware
    int           recent_hits;
    float         attention;
} Line;

Line cache_lru[SETS][WAYS]; //seperate 16x4 caches for each policy
Line cache_llm[SETS][WAYS];

int g_time = 1; //counter for timestamp purposes

static inline float clamp(float v, float lo, float hi) { //clamps value to 0-1.0
    return v < lo ? lo : (v > hi ? hi : v);
}
static inline int set_of(unsigned long addr) { //finds the set (row) of an addr
    return (int)((addr >> LOG2_LINE) % SETS);
}
static inline unsigned long tag_of(unsigned long addr) { //generates tag 
    return addr >> (LOG2_LINE + 4); 
}

static float norm_reuse(int h) { //normalizes the amount of hits to 0-1.0
    if (h > WINDOW) h = WINDOW;
    return (float)h / WINDOW;
}
static float norm_recency(int last_used) { //normalizes how recently a line was used to 0-1.0
    int age = g_time - last_used;
    if (age > WINDOW) age = WINDOW;
    return 1.0f - (float)age / WINDOW;
}
static float score(const Line *l) { //calculates score 
    return W_REUSE   * norm_reuse(l->recent_hits)
         + W_ATTN    * l->attention
         + W_RECENCY * norm_recency(l->last_used);
}
static void decay_set(int set) { //every time a set is accessed, every line in that set loses some weight
    for (int i = 0; i < WAYS; i++)
        if (cache_llm[set][i].valid)
            cache_llm[set][i].attention =
                clamp(cache_llm[set][i].attention - ATTN_DECAY, ATTN_MIN, ATTN_MAX);
}

static int victim_lru(int set) { //LRU logic for determining victim. returns the empty slot if one exists, otherwise kicks out the oldest
    int v = 0, oldest = cache_lru[set][0].last_used;
    for (int i = 0; i < WAYS; i++) {
        if (!cache_lru[set][i].valid) return i;
        if (cache_lru[set][i].last_used < oldest) {
            oldest = cache_lru[set][i].last_used; v = i;
        }
    }
    return v;
}
static int victim_llm(int set) { //Same general structure as LRU but this time adds score into the determination, lowest score instead of oldest
    int v = -1; float best = 100;//acts as impossibly high score so something is always marked as worst
    for (int i = 0; i < WAYS; i++) {
        if (!cache_llm[set][i].valid) return i; 
        float s = score(&cache_llm[set][i]);
        if (s < best) { best = s; v = i; }
    }
    return v;
}

static int access_lru(unsigned long addr) { //compute the tag and the set for the address
    int s = set_of(addr); unsigned long t = tag_of(addr);
    for (int i = 0; i < WAYS; i++) {
        if (cache_lru[s][i].valid && cache_lru[s][i].tag == t) {//search for matching tag
            cache_lru[s][i].last_used = g_time; return 1; //return 1 = HIT
        }
    }
    int v = victim_lru(s); //if not found chooose victim
    cache_lru[s][v] = (Line){ .valid=1, .tag=t, .last_used=g_time };
    return 0; //return 0 = MISS 
}


static int access_llm(unsigned long addr, char op, float trace_attn) { //same general setup as LRU version with extras
    int s = set_of(addr); unsigned long t = tag_of(addr);
    decay_set(s); //decay all lines in this set 

    for (int i = 0; i < WAYS; i++) {
        if (cache_llm[s][i].valid && cache_llm[s][i].tag == t) { //search for a HIT 
            if (g_time - cache_llm[s][i].last_used <= WINDOW) //if the previous HIT was recent (within window) increment the HIT counter
                cache_llm[s][i].recent_hits++;
            else                                             //if not recent, reset counter to 1 
                cache_llm[s][i].recent_hits = 1;

            float bump = (op == 'W') ? ATTN_WRITE_BUMP : ATTN_HIT_BUMP; //bumps value for being accessed at all, regardless of time 
            float target = trace_attn; //this blends the value listed in the trace with the existing calculated value to smooth transitions of values
            float blended = cache_llm[s][i].attention * 0.85f + target * 0.15f; //85% comes from the existing value, 15% from the trace
            cache_llm[s][i].attention = clamp(blended + bump, ATTN_MIN, ATTN_MAX); //ensures bump doesnt cause value to exceed 1.0
            cache_llm[s][i].last_used = g_time;
            return 1; //HIT
        }
    }

    int v = victim_llm(s); //on a miss, the weight is directly taken from the listed trace weight 
    cache_llm[s][v] = (Line){
        .valid       = 1,
        .tag         = t,
        .recent_hits = 1,
        .attention   = trace_attn,   
        .last_used   = g_time
    };
    return 0; //MISS
}

typedef struct { long hits, misses; } Stats; //keeps totals for each policy organized to print 

static void print_stats(const char *label, const Stats *s) { //neatly prints the stats for 1 policy 
    long total = s->hits + s->misses;
    printf("  %-24s hits=%-8ld misses=%-8ld  hit rate=%.2f%%\n",
           label, s->hits, s->misses,
           total ? 100.0 * s->hits / total : 0.0);
}

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "Usage: %s trace.txt\n", argv[0]);
        return 1;
    }
    FILE *fp = fopen(argv[1], "r");
    if (!fp) { perror("fopen"); return 1; }

    memset(cache_lru, 0, sizeof(cache_lru)); //zeroes out caches 
    memset(cache_llm, 0, sizeof(cache_llm));

    printf("Cache: %d sets x %d ways = %d slots\n\n", //prints cache dimensions 
           SETS, WAYS, SETS*WAYS);

    char          op;
    unsigned long addr;
    float         attn;
    Stats         s_lru={0}, s_llm={0};

    while (fscanf(fp, " %c %lx %f", &op, &addr, &attn) == 3) { //reads trace file. Each line has: op (R or W), addr, attn (weight)
        int h;

        h = access_lru(addr); //LRU cache process the access
        s_lru.hits += h; s_lru.misses += !h;

        h = access_llm(addr, op, attn); //LLM cache processes the access
        s_llm.hits += h; s_llm.misses += !h;

        g_time++; //time increments 
    }
    fclose(fp);

    printf("Results:\n");
    print_stats("LRU",       &s_lru);
    print_stats("LLM-AWARE", &s_llm);

    long tot_lru = s_lru.hits + s_lru.misses; //calculates total access for each policy (should always be equal)
    long tot_llm = s_llm.hits + s_llm.misses;
    if (tot_lru && tot_llm) { //divide by 0 check
        double lru_r = 100.0 * s_lru.hits / tot_lru; //calculates percentage of hit rate for each policy 
        double llm_r = 100.0 * s_llm.hits / tot_llm;
        printf("\n  LLM-AWARE vs LRU: %+.2f pp\n", llm_r - lru_r); //prints the difference between the policies 
    }
    return 0;
}