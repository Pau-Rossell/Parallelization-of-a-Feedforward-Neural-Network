/**
 *  main.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de
 * l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona Created on: 31
 * gen. 2019 Last modified: fall 24 (curs 24-25) Author: ecesar, asikora
 *  Modified: Blanca Llauradó, Christian Germer
 *
 *  Descripció:
 *  Funció que entrena la xarxa neuronal definida + Funció que fa el test del
 * model entrenat + programa principal.
 *
 *  El temps que es mostra inclou tant l’entrenament com la prova,
 *  inclosa la càrrega dels dos conjunts de dades.
 *
 *  printRecognized() compta els encerts i mostra la predicció com a dígit
 *  en mode debug 2.
 */

#include "main.h"

#include <fcntl.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

/**
 * @brief Allibera les imatges d'un conjunt de patrons.
 *
 * @details Allibera la memòria de cada imatge i, al final, el vector de
 * punters que les conté.
 *
 * @param np Nombre d'imatges del conjunt.
 * @param input Vector de punters a les imatges.
 */
void freeInput(int np, char** input) {
    for (int i = 0; i < np; i++)
        free(input[i]);
    free(input);
}

/**
 * @brief Tria la classe predita i compta l'encert del patró de prova.
 *
 * @details Cerca l'activació més alta a la capa de sortida. En cas d'empat
 * conserva l'índex més baix. Si l'índex coincideix amb Validation[p],
 * incrementa total. Amb el nivell de depuració 2 mostra la predicció com
 * a caràcter, l'etiqueta real i les activacions de sortida.
 *
 * @param p Índex del patró dins del conjunt de prova.
 * @param Output Capa de sortida amb les activacions del patró.
 */
void printRecognized(int p, layer Output) {
    int imax = 0;

    for (int i = 1; i < num_out_layer; i++)
        if (Output.actv[i] > Output.actv[imax])
            imax = i;

    if (imax == Validation[p])
        total++;

    if (debug == 2) {
        printf("Patró %d sembla %c i és %d", p, '0' + imax,
               Validation[p]);
        for (int k = 0; k < num_out_layer; k++)
            printf("   %f", Output.actv[k]);
        printf("\n");
    }
}

/**
 * @brief Entrena la xarxa neuronal amb el conjunt d'entrenament.
 *
 * @details Carrega tots els patrons d'entrenament amb loadPatternSet().
 * En cada època barreja els índexs del conjunt i processa els lots complets.
 * Abans de cada lot reinicia els gradients acumulats.
 * Per cada patró calcula la sortida, la pèrdua i la contribució al gradient.
 * Al final del lot actualitza els pesos i els biaixos.
 * Els patrons del lot incomplet queden fora de l’època.
 * La pèrdua que es mostra és la mitjana dels patrons processats,
 * avaluats amb els pesos vigents al seu lot. Amb el nivell de depuració 1
 * espera una entrada després de cada època. Al final allibera les imatges.
 *
 * @see loadPatternSet(), init_deltas(), feed_input(), forward_prop(),
 * compute_loss(), back_prop(), update_weights(), freeInput()
 */
void train_neural_net() {
    printf("\nTraining...\n");

    if ((input = loadPatternSet(num_training_patterns, dataset_training_path,
                                1)) == NULL) {
        printf("Loading Patterns: Error!!\n");
        exit(-1);
    }

    int ranpat[num_training_patterns];

    for (int p = 0; p < num_training_patterns; p++)
        ranpat[p] = p;

    for (int it = 0; it < num_epochs; it++) {
        float loss = 0;
        // Barreja els índexs dels patrons abans de formar els lots.
        for (int p = 0; p < num_training_patterns; p++) {
            int x = rando();
            int np = (x * x) % num_training_patterns;
            int op = ranpat[p];
            ranpat[p] = ranpat[np];
            ranpat[np] = op;
        }

        int num_batches = num_training_patterns / batch_size;
        int images_used = num_batches * batch_size;
        for (int nb = 0; nb < num_batches; nb++) {
            init_deltas();
            for (int i = nb*batch_size; i < (nb+1)*batch_size; i++) {
                int p = ranpat[i];

                feed_input(p);
                forward_prop();
                loss += compute_loss(p);
                back_prop(p);
            }
            update_weights();
        }

        printf("Epoch %d Loss: %f\n", it, loss/images_used);
        if (debug == 1) getchar();
    }
    freeInput(num_training_patterns, input);
}

/**
 * @brief Avalua la xarxa entrenada amb el conjunt de prova.
 *
 * @details Carrega les imatges i les etiquetes de prova. Copia els píxels
 * de cada imatge a la capa d'entrada, calcula les activacions de sortida
 * i compara la classe predita amb l'etiqueta real. Mostra el total
 * d'encerts i allibera les imatges.
 *
 * @see loadPatternSet(), forward_prop(), printRecognized(), freeInput()
 */
void test_nn() {
    char** rSet;

    printf("\nTesting...\n");

    if ((rSet = loadPatternSet(num_test_patterns, dataset_test_path, 0)) ==
        NULL) {
        printf("Error!!\n");
        exit(-1);
    }

    for (int i = 0; i < num_test_patterns; i++) {
        for (int j = 0; j < num_neurons[0]; j++)
            lay[0].actv[j] = rSet[i][j];

        forward_prop();
        printRecognized(i, lay[num_layers - 1]);
    }

    printf("\nTotal encerts = %d (/%d) \n", total, num_test_patterns);
    freeInput(num_test_patterns, rSet);
}

/**
 * @brief Executa el procés complet d'entrenament i prova de la xarxa.
 *
 * @details Llegeix la configuració i inicialitza la xarxa. Mesura el temps
 * de l'entrenament i de la prova, inclosa la càrrega dels dos conjunts.
 * Després d'aturar el cronòmetre, allibera la memòria i mostra el temps.
 *
 * @param argc Nombre d'arguments de la línia d'ordres.
 * @param argv Arguments de la línia d'ordres. El primer argument opcional
 * indica el fitxer de configuració.
 * @return 0 al final de l'execució normal.
 */
int main(int argc, char** argv) {
    if (debug == 1)
        printf("argc = %d \n", argc);
    if (argc <= 1)
        readConfiguration("configuration/configfile.txt");
    else
        readConfiguration(argv[1]);

    if (debug == 1)
        printf("FINISH CONFIG \n");

    // Inicialitza la xarxa neuronal.
    if (init() != SUCCESS_INIT) {
        printf("Error in Initialization...\n");
        exit(0);
    }

    // Inicia el cronòmetre.
    struct timeval begin;
    gettimeofday(&begin, 0);

    train_neural_net();

    test_nn();

    // Atura el cronòmetre i calcula el temps transcorregut.
    double elapsed = elapsedT(begin);

    if (dinit() != SUCCESS_DINIT)
        printf("Error in Dinitialization...\n");

    printf("\n\nGoodbye! (%f sec)\n\n", elapsed);

    return 0;
}