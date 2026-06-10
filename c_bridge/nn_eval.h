/*
 * nn_eval.h — Neural network evaluation interface for Sophia
 *
 * Drop-in replacement for evaluate() in evaluation.h.
 * Compile with -DUSE_NN_EVAL to activate NN evaluation.
 * Without the flag, nnEvaluate() falls back to evaluate().
 */

#ifndef NN_EVAL_H
#define NN_EVAL_H

#include "../sophia-master/sophia-master/src/typedefs.h"

/*
 * Load neural network weights from a .nnue binary file.
 * Call once at startup after initBitboards() / initZobrist().
 * Returns 1 on success, 0 on failure.
 */
int initNNEval(const char* path);

/*
 * Evaluate a board position using the loaded neural network.
 * Falls back to classic PST eval if weights are not loaded.
 *
 * Returns score in centipawns from WHITE's perspective.
 */
int nnEvaluate(Board board, int result);

/*
 * Release allocated weight buffers.
 */
void freeNNEval(void);

#endif /* NN_EVAL_H */
