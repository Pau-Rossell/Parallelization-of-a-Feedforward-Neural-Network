/*
 *  training.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: 31 gen. 2019
 *  Last modified: fall 24 (curs 24-25)
 *  Author: ecesar, asikora
 *  Modified: Blanca Llauradó, Christian Germer
 *
 *  Descripció:
 *  Funcions per entrenar la xarxa neuronal.
 *
 * Les activacions es reutilitzen per patró i els gradients s’acumulen per lot.
 */

#include "training.h"

#include <math.h>
#include <stdio.h>


/**
 * @brief Copia un patró d'entrenament a la capa d'entrada.
 *
 * @details Copia els píxels de input[i] a lay[0].actv i els converteix
 * en valors en coma flotant.
 *
 * @param i Índex del patró dins del conjunt d'entrenament.
 */
void feed_input(int i) {
    for (int j = 0; j < num_neurons[0]; j++)
        lay[0].actv[j] = input[i][j];
}

/**
 * @brief Posa a zero els gradients acumulats abans de processar un lot.
 *
 * @details Per a cada parell de capes consecutives, reinicia dw a la capa
 * d'origen i dbias a la capa de destinació. back_prop() hi suma les
 * contribucions de cada patró del lot.
 *
 * @see back_prop(), update_weights()
 */
void init_deltas() {
    for (int i = 0; i < num_layers - 1; i++) {
        for (int j = 0; j < num_neurons[i + 1]; j++)
            lay[i + 1].dbias[j] = 0.0f;
        for (int j = 0; j < num_neurons[i + 1] * num_neurons[i]; j++) 
            lay[i].dw[j] = 0.0;
    }
}

/**
 * @brief Calcula les activacions de la xarxa a partir de la capa d'entrada.
 *
 * @details Recorre les capes des de la primera després de l'entrada fins a
 * la de sortida. Per a cada neurona j de la capa i, suma el biaix i els
 * productes dels pesos entrants per les activacions de la capa anterior.
 * Els pesos són a lay[i - 1].out_weights, amb una fila per neurona
 * de destinació. Desa el resultat a z[j].
 *
 * Aplica ReLU a les capes ocultes i la sigmoide a la capa de sortida.
 * Desa el resultat a actv[j]. Amb el nivell de depuració 1 mostra les
 * activacions i les preactivacions que calcula.
 */
void forward_prop() {
    for (int i = 1; i < num_layers; i++) {
        if (debug == 1) printf("Valors activació capa %d \n", i);
        for (int j = 0; j < num_neurons[i]; j++) {
            lay[i].z[j] = lay[i].bias[j];
            for (int k = 0; k < num_neurons[i - 1]; k++)
                lay[i].z[j] +=
                    ((lay[i - 1].out_weights[j * num_neurons[i - 1] + k]) *
                     (lay[i - 1].actv[k]));
            if (i < num_layers - 1)  // Funció d'activació ReLU per a les capes ocultes
                lay[i].actv[j] = ((lay[i].z[j]) < 0) ? 0 : lay[i].z[j];
            else  // Funció d'activació sigmoide per a la capa de sortida
                lay[i].actv[j] = 1 / (1 + exp(-lay[i].z[j]));
            if (debug == 1) printf("%f %f ", lay[i].actv[j], lay[i].z[j]);
        }
        if (debug == 1) printf("\n\n");
    }
}

/**
 * @brief Calcula la pèrdua d'un patró d'entrenament.
 *
 * @details Compara les activacions actuals de la capa de sortida amb
 * desired_outputs[i]. Suma la meitat del quadrat de la diferència per a
 * cada neurona de sortida.
 *
 * @param i Índex del patró amb què s'han calculat les activacions.
 * @return Pèrdua del patró.
 */
float compute_loss(int i) {
    int output_layer = num_layers - 1;
    double loss = 0.0;

    for (int j = 0; j < num_neurons[output_layer]; j++) {
        double score = lay[output_layer].actv[j];
        double error = score - desired_outputs[i][j];
        loss += 0.5 * error * error;
    }

    return (float)loss;
}

/**
 * @brief Propaga el gradient de la pèrdua d'un patró cap a l'entrada.
 *
 * @details A la sortida, dz és l'error de cada neurona multiplicat per
 * la derivada de la sigmoide. A les capes ocultes, s'obté aplicant la
 * derivada de ReLU al gradient rebut a dactv. El codi pren un pendent
 * d'1 quan la preactivació és zero.
 *
 * Per a cada connexió, suma a dw el producte de l'activació de la neurona
 * d'origen per dz de la neurona de destinació. Suma el gradient del biaix
 * a dbias de la capa de destinació. Aquests dos vectors acumulen les
 * contribucions dels patrons del lot.
 *
 * Reinicia dactv abans de sumar-hi les contribucions ponderades pels pesos.
 * Si hi ha capes ocultes, a la primera capa oculta els píxels només es fan
 * servir per calcular els gradients dels pesos.
 *
 * @param p Índex del patró amb què s'han calculat les activacions.
 * @see init_deltas(), compute_loss(), update_weights()
 */
void back_prop(int p) {
    // Capa de sortida
    for (int k = 0; k < num_neurons[num_layers - 2]; k++) 
        lay[num_layers - 2].dactv[k] = 0;

    for (int j = 0; j < num_neurons[num_layers - 1]; j++) {
        lay[num_layers - 1].dz[j] =
            (lay[num_layers - 1].actv[j] - desired_outputs[p][j]) *
            (lay[num_layers - 1].actv[j]) * (1 - lay[num_layers - 1].actv[j]);
        lay[num_layers - 1].dbias[j] += lay[num_layers - 1].dz[j];
    }

    for (int j = 0; j < num_neurons[num_layers - 1]; j++) {
        for (int k = 0; k < num_neurons[num_layers - 2]; k++) {
            lay[num_layers - 2].dw[j * num_neurons[num_layers - 2] + k] +=
                (lay[num_layers - 1].dz[j] * lay[num_layers - 2].actv[k]);
            lay[num_layers - 2].dactv[k] +=          
                lay[num_layers - 2].out_weights[j * num_neurons[num_layers - 2] + k] *
                lay[num_layers - 1].dz[j];
        }
    }

    // Capes ocultes
    for (int i = num_layers - 2; i > 0; i--) {
        if ( i > 1 )
            for (int k = 0; k < num_neurons[i - 1]; k++)
                lay[i - 1].dactv[k] = 0;

        for (int j = 0; j < num_neurons[i]; j++) {
            lay[i].dz[j] = (lay[i].z[j] >= 0) ? lay[i].dactv[j] : 0;

            for (int k = 0; k < num_neurons[i - 1]; k++) {
                lay[i - 1].dw[j * num_neurons[i - 1] + k] +=
                    lay[i].dz[j] * lay[i - 1].actv[k];

                if (i > 1)
                    lay[i - 1].dactv[k] +=
                        lay[i - 1].out_weights[j * num_neurons[i - 1] + k] *
                        lay[i].dz[j];
            }
            lay[i].dbias[j] += lay[i].dz[j];
        }
    }
}

/**
 * @brief Actualitza els pesos i els biaixos després de processar el lot.
 *
 * @details A cada pes sortint de la capa d'origen i a cada biaix de la
 * capa de destinació hi resta el gradient acumulat multiplicat per la
 * taxa d'aprenentatge alpha. Els gradients són la suma de les
 * contribucions dels patrons del lot.
 *
 * @see init_deltas(), back_prop()
 */
void update_weights(void) {
    for (int i = 0; i < num_layers - 1; i++) {
        for (int j = 0; j < num_neurons[i + 1]; j++)
            for (int k = 0; k < num_neurons[i]; k++)  // Actualitza els pesos
                lay[i].out_weights[j * num_neurons[i] + k] =
                    (lay[i].out_weights[j * num_neurons[i] + k]) -
                    (alpha * lay[i].dw[j * num_neurons[i] + k]);

        for (int j = 0; j < num_neurons[i + 1]; j++)  // Actualitza els biaixos
            lay[i + 1].bias[j] = lay[i + 1].bias[j] - (alpha * lay[i + 1].dbias[j]);
    }
}
