import numpy as np
import scipy
import matplotlib.pyplot as plt

#params
hx = 0.01 # spatial step size x direction
hy = hx # spatial step size y direction
dt = 0.1 # time step size

res = [100,100] # grid resolution
fT = 10 # final time

nu = 1 # viscocity

def disDivergence(u, i, j, hx,hy):
    div = (u[0, i+1, j]-u[0,i,j])/hx+(u[1,i,j+1]-u[1,i,j])/hy
    return div

def pGradient(p, i, j, hx, hy):
    dpdx = (p[i+1,j]-p[i,j])/hx
    dpdy = (p[i,j+1]-p[i,j])/hy
    return np.array([dpdx,dpdy])

def disDiffusion(u, i, j, hx, hy):
    
    return

def convection():

    return