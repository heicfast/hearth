#define LAST __COUNTER__
int first = __COUNTER__;
int second = LAST;
int third = __COUNTER__;
