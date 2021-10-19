## Debug the project with QtCreator

Follow the below steps

### 1. Build swift_vio as described earlier.

### 2. Open swift_vio with QtCreator

Open QtCreator by

```
source /opt/ros/melodic/setup.bash # or .zsh
/opt/Qt/Tools/QtCreator/bin/qtcreator
```

Then, open swift_vio_ws/src/swift_vio/CMakeLists.txt in QtCreator. 

If a dialog warning "the CMakeCache.txt file or the project configuration has changed",
comes up with two buttons, "Overwrite Changes in CMake" and 
"Apply Changes to Project" with the former being the default one. 
To avoid adding CMAKE_PREFIX_PATH in future builds with catkin in a terminal,
the "Apply Changes to Project" option is recommended.

To enable building test targets inside QtCreator, you may need to turn on 
"CATKIN_ENABLE_TESTING" in the CMake section of Building Settings and 
select the *_test target in a newly added Build Step from the Build Steps section.
The default target "all" may not emcompass building some test targets.

To solve the error about loading shared libraries libmetis.so, 
add the lib path of gtsam to LD_LIBRARY_PATH as below inside the terminal or 
the Run Environment in QtCreator (Projects > Build and Run > Run > Run Environment).

```
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/usr/local/lib
```

## Debug repeatable exceptions in QtCreator
Make QtCreator break on exceptions, referring to [here](https://stackoverflow.com/questions/16735413/how-can-i-make-qtcreator-break-on-exceptions).

## Debug erratic exceptions
Use debug_estimator_exception app

## Dynamic code analysis
Build with option -DUSE_SANITIZER=Address.


