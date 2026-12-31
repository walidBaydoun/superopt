// Adds two 2-bit numbers. a = 3; b is 0, 1, 2 and 3 at once, so all four sums are computed in one run.
OPENQASM 3.0;
include "stdgates.inc";
qubit[6] q;                      // carry in, b0, a0, b1, a1, carry out
bit[3] sum;

x q[2]; x q[4];                  // a = 3
h q[1]; h q[3];                  // b = 0 + 1 + 2 + 3
cx q[2], q[1]; cx q[2], q[0]; ccx q[0], q[1], q[2];
cx q[4], q[3]; cx q[4], q[2]; ccx q[2], q[3], q[4];
cx q[4], q[5];
ccx q[2], q[3], q[4]; cx q[4], q[2]; cx q[2], q[3];
ccx q[0], q[1], q[2]; cx q[2], q[0]; cx q[0], q[1];
sum[0] = measure q[1];
sum[1] = measure q[3];
sum[2] = measure q[5];
