# By default I use aravis 0.8, from the system
# Change these to use aravis 0.10 and/or to use a local aravis build
ARAVIS_MAJOR_VERSION := 0.8
# ARAVIS_DIR := /home/dima/projects/aravis/


include choose_mrbuild.mk
include $(MRBUILD_MK)/Makefile.common.header

PROJECT_NAME := mrcam
ABI_VERSION  := 0
TAIL_VERSION := 0

VERSION := $(VERSION_FROM_PROJECT)

LIB_SOURCES := \
  mrcam.c \
  clahe.cc \
  equalize-fieldscale.c

BIN_SOURCES := \
  mrcam-test.c

CFLAGS    += --std=gnu99
CCXXFLAGS += -Wno-missing-field-initializers -Wno-unused-variable -Wno-unused-parameter

# to avoid benign warnings about casting the various mrcam_callback_image_TYPE_t
# to each other. These don't matter
CCXXFLAGS += -Wno-cast-function-type

# For the equalization
CXXFLAGS_CV := $(shell pkg-config --cflags opencv4 2>/dev/null || pkg-config --cflags opencv5 2>/dev/null || pkg-config --cflags opencv 2>/dev/null)
clahe.o: CCXXFLAGS += $(CXXFLAGS_CV)
LDLIBS             += -lopencv_imgproc -lopencv_core


# stolen docstring logic from Makefile.common.footer
%.usage.h: %.usage
	< $^ sed 's/\\/\\\\/g; s/"/\\"/g; s/^/"/; s/$$/\\n"/;' > $@
EXTRA_CLEAN += mrcam-test.usage.h

mrcam-test.o: mrcam-test.usage.h
mrcam-test.o: CPPFLAGS += -fopenmp
mrcam-test:   LDFLAGS  += -fopenmp
mrcam-test:   LDLIBS += -lmrcal

ifeq ($(ARAVIS_DIR),)
  CFLAGS += $(shell $(or $(PKG_CONFIG),pkg-config) --cflags aravis-$(ARAVIS_MAJOR_VERSION))
  LDLIBS += $(shell $(or $(PKG_CONFIG),pkg-config) --libs   aravis-$(ARAVIS_MAJOR_VERSION))
else
  LDLIBS += -laravis-$(ARAVIS_MAJOR_VERSION)

  CFLAGS  += -I$(ARAVIS_DIR)/src -I$(ARAVIS_DIR)/build/src
  LDFLAGS += -L$(ARAVIS_DIR)/build/src -Wl,-rpath=$(ARAVIS_DIR)/build/src

  CFLAGS += $(shell $(or $(PKG_CONFIG),pkg-config) --cflags glib-2.0)
  LDLIBS += $(shell $(or $(PKG_CONFIG),pkg-config) --libs   glib-2.0)


endif

LDLIBS += -lavutil -lswscale


DIST_INCLUDE := \
  mrcam.h \
  util.h

DIST_BIN := \
	mrcam \
	mrcam-equalize \
	mrcam-focus \
	mrcam-stereo \
	mrcam-test
# Do NOT try to build mrcam from mrcam.c. This is required so that building
# mrcam.1 does not try to rebuild mrcam
mrcam: ;
DIST_MAN := $(addsuffix .1,$(DIST_BIN))
$(DIST_MAN): %.1: %.pod
	pod2man --center="mrcam: machine-vision camera interface" --name=MRCAM --release="mrcam $(VERSION)" --section=1 $< $@
%.pod: %
	$(MRBUILD_BIN)/make-pod-from-help $< > $@.tmp && cat footer.pod >> $@.tmp && mv $@.tmp $@
EXTRA_CLEAN += $(DIST_MAN) $(patsubst %.1,%.pod,$(DIST_MAN))


######### python stuff
mrcam-pywrap.o: $(addsuffix .h,$(wildcard *.docstring))
mrcam$(PY_EXT_SUFFIX): mrcam-pywrap.o libmrcam.so
	$(PY_MRBUILD_LINKER) $(PY_MRBUILD_LDFLAGS) $(LDFLAGS) $(PY_MRBUILD_LDFLAGS) $< -lmrcam -lmrcal -o $@

PYTHON_OBJECTS := mrcam-pywrap.o

# In the python api I have to cast a PyCFunctionWithKeywords to a PyCFunction,
# and the compiler complains. But that's how Python does it! So I tell the
# compiler to chill
$(PYTHON_OBJECTS): CFLAGS += -Wno-cast-function-type
$(PYTHON_OBJECTS): CFLAGS += $(PY_MRBUILD_CFLAGS)

DIST_PY3_MODULES := mrcam$(PY_EXT_SUFFIX) mrcam_fltk.py mrcam_argparse.py Fl_gnuplotlib.py

all: mrcam$(PY_EXT_SUFFIX)


include $(MRBUILD_MK)/Makefile.common.footer
