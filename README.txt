To run this project, you must have numpy, pandas, matplotlib, stablebasline3, and gymnasium installed.

Once that is true, you can run via: $python3 ./CartPolePPO.py <Iterations>

If there is a current ppo-cartpole.zip model, the script will load that model and skip training. If that file is not present, the script will train a new model with the given integer number of iterations.

Once the training is done, matplotlib will plot the reward curves and other information useful for training. Once the plots are closed, it will run 2000 iterations of the new model with human rendering to visualize the output.

Also, the final report is in the ECE5930_Final_Report.pdf file.
