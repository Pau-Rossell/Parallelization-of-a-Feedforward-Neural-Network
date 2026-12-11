/*
 *  initialize.c
 *
 *  Arxiu reutilitzat de l'assignatura de Computació d'Altes Prestacions de l'Escola d'Enginyeria de la Universitat Autònoma de Barcelona
 *  Created on: fall 21 (curs 21-22)
 *  Last modified: fall 24 (curs 24-25)
 *  Author: Blanca Llauradó,
 *  Modified: Christian Germer, Eduardo i Ania (programació de dinit 30-01-25)
 *
 *  Descripció:
 *  Funcions auxiliars per la creació de l'arquitectura de la xarxa neuronal d'acord amb els paràmetres
 *  indicats en l'arxiu de configuració.
 *
 *
 */

#include "initialize.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/**
 * @brief Inicialitza la xarxa neuronal amb la configuració carregada.
 *
 * @details Delega la creació de les capes i dels paràmetres inicials a
 * create_architecture().
 *
 * @return SUCCESS_INIT si la creació acaba correctament o ERR_INIT
 * si create_architecture() retorna un error.
 */
int init() {
    if (create_architecture() != SUCCESS_CREATE_ARCHITECTURE) {
        printf("Error in creating architecture...\n");
        return ERR_INIT;
    }

    return SUCCESS_INIT;
}

/**
 * @brief Allibera la memòria de la xarxa i de les etiquetes.
 *
 * @details Allibera les dades de cada capa i el vector de capes. Després
 * allibera les sortides esperades d'entrenament, les etiquetes de prova
 * i el vector amb el nombre de neurones de cada capa.
 *
 * @return SUCCESS_DINIT un cop alliberada la memòria.
 */
int dinit() {
    for (int i = 0; i < num_layers; i++)
        free_layer(lay[i]);
    free(lay);
    for (int i = 0; i < num_training_patterns; i++)
        free(desired_outputs[i]);
    free(desired_outputs);
    free(Validation);
    free(num_neurons);
    return SUCCESS_DINIT;
}

/**
 * @brief Crea les capes i inicialitza els paràmetres de la xarxa.
 *
 * @details Reserva el vector de capes i crea cadascuna amb la mida
 * configurada i la de la capa següent. La capa de sortida es crea amb
 * zero neurones a la capa següent. Després crida initialize_weights().
 *
 * @return SUCCESS_CREATE_ARCHITECTURE si la inicialització acaba
 * correctament o ERR_CREATE_ARCHITECTURE si initialize_weights() falla.
 */
int create_architecture() {
    lay = (layer *)malloc(num_layers * sizeof(layer));

    for (int i = 0; i < num_layers; i++)
        lay[i] = create_layer(num_neurons[i],
                              (i < (num_layers - 1)) ? num_neurons[i + 1] : 0);

    if (initialize_weights() != SUCCESS_INIT_WEIGHTS) {
        printf("Error Initilizing weights...\n");
        return ERR_CREATE_ARCHITECTURE;
    }

    return SUCCESS_CREATE_ARCHITECTURE;
}

/**
 * @brief Assigna els pesos i biaixos inicials de la xarxa.
 *
 * @details Per a cada connexió, extreu els pesos d'un interval simètric de
 * radi sqrt(2 / n), on n és el nombre de neurones de la capa d'origen.
 * També posa a zero els gradients dels pesos. Per als biaixos de les
 * capes ocultes i de sortida, calcula el radi amb la mida de la capa
 * anterior.
 *
 * @return SUCCESS_INIT_WEIGHTS si completa la inicialització o
 * ERR_INIT_WEIGHTS si el vector de capes és NULL.
 */
int initialize_weights() {
    if (lay == NULL) {
        printf("No layers in Neural Network...\n");
        return ERR_INIT_WEIGHTS;
    }

    for (int i = 0; i < num_layers - 1; i++) {
        for (int j = 0; j < num_neurons[i]; j++) {
            for (int k = 0; k < num_neurons[i + 1]; k++) {
                lay[i].out_weights[k * num_neurons[i] + j] =
                    random_between_two(-sqrt((float)2 / (float)num_neurons[i]),
                                       sqrt((float)2 / (float)num_neurons[i]));
                lay[i].dw[k * num_neurons[i] + j] = 0.0;
            }

            if (i > 0)
                lay[i].bias[j] = random_between_two(
                    -sqrt((float)2 / (float)num_neurons[i - 1]),
                    sqrt((float)2 / (float)num_neurons[i - 1]));
        }
    }

    for (int j = 0; j < num_neurons[num_layers - 1]; j++)
        lay[num_layers - 1].bias[j] = random_between_two(
            -sqrt((float)2 / (float)num_neurons[num_layers - 2]),
            sqrt((float)2 / (float)num_neurons[num_layers - 2]));

    return SUCCESS_INIT_WEIGHTS;
}