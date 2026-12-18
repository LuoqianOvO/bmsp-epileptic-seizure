clear; clc;

T = readtable('data.csv');

disp('Table size:');
disp(size(T));

disp('Variable names:');
disp(T.Properties.VariableNames);

disp('First few rows:');
disp(head(T));

disp('Class distribution:');
disp(countcats(categorical(T.y)));
