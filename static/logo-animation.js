const card = document.querySelector('.card');
    const forward = card.querySelector('.forward');
    const backward = card.querySelector('.backward');

    let state = "idle"; // "idle" | "forward" | "backward"

    const activate = (video, other) => {
      other.pause();

      video.currentTime = 0;
      video.play().catch(() => {});

      setTimeout(() => {
        other.classList.remove("active");
        video.classList.add("active");
      }, 100)
    };

    const playForward = () => {
      if (state === "forward") return;
      activate(forward, backward);
      state = "forward";
    };

    const playBackward = () => {
      if (state === "backward") return;
      activate(backward, forward);
      state = "backward";
    };

    // Hover in/out
    card.addEventListener("pointerenter", () => {
      // If user comes back while backward is playing, flip to forward immediately
      playForward();
    });

    card.addEventListener("pointerleave", () => {
      // If user leaves while forward is still playing (not finished), start backward
      playBackward();
    });

    // End handling
    forward.addEventListener("ended", () => {
      // Stay on last frame until user leaves
      state = "forward-ended";
    });

    backward.addEventListener("ended", () => {
      // Reached start — pause and freeze on first frame
      backward.pause();
      backward.currentTime = backward.duration; // freeze first frame
      state = "idle";
    });