// Spreads one qubit over three, flips one of them by mistake, finds out which, and flips it back.
OPENQASM 3.0;
include "stdgates.inc";
qubit[5] q;                      // three data qubits, two helpers
bit[2] syn;                      // what the helpers say
bit[3] c;

ry(1.1) q[0];
cx q[0], q[1]; cx q[0], q[2];
x q[1];                          // the mistake
cx q[0], q[3]; cx q[1], q[3];
cx q[1], q[4]; cx q[2], q[4];
syn[0] = measure q[3];
syn[1] = measure q[4];
if (syn == 1) { x q[0]; }
if (syn == 3) { x q[1]; }
if (syn == 2) { x q[2]; }
c[0] = measure q[0];
c[1] = measure q[1];
c[2] = measure q[2];
